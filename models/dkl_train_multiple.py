import os
import random
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy
from sklearn.metrics import accuracy_score
from tqdm import tqdm

import gpytorch
from gpytorch.likelihoods import BernoulliLikelihood
from gpytorch.mlls import VariationalELBO
from gpytorch.models import ApproximateGP
from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy


from resnet_train_multiple import CustomResNet50, ImageNetDataModuleMultiple


# -----------------------------------------------------------------------------
# ModifiedResNet50: expose features + logits for DKL
# -----------------------------------------------------------------------------
class ModifiedResNet50(torch.nn.Module):
    def __init__(self, original_model):
        super(ModifiedResNet50, self).__init__()
        self.base_model = original_model.base_model  # ResNet50 backbone
        self.classifier = original_model.classifier  # Custom classifier

        # Optional: freeze base, train only classifier
        # for p in self.base_model.parameters():
        #     p.requires_grad = False
        # for p in self.classifier.parameters():
        #     p.requires_grad = True

    def forward(self, x):
        x = self.base_model(x)  # expected shape: [B, 2048]
        features = x
        logits = self.classifier(x)
        return features, logits


# -----------------------------------------------------------------------------
# GP Classifier
# -----------------------------------------------------------------------------
class GPClassifier(ApproximateGP):
    def __init__(self, inducing_points):
        # inducing_points: [M, D]
        variational_distribution = CholeskyVariationalDistribution(inducing_points.size(0))
        variational_strategy = VariationalStrategy(
            self, inducing_points, variational_distribution, learn_inducing_locations=True
        )
        super(GPClassifier, self).__init__(variational_strategy)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel()
        )

        # ZeroMean typically has no params; keep guard if swapped later
        for _, param in self.mean_module.named_parameters():
            param.requires_grad = True

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


# -----------------------------------------------------------------------------
# DKL Lightning Module
# -----------------------------------------------------------------------------
class DKLModel(pl.LightningModule):
    def __init__(self,num_classes,inducing_points,learning_rate=1e-3,resnet_checkpoint_path=None,checkpoint_path=None,feat_mu=None,feat_std=None):
        super().__init__()
        self.learning_rate = learning_rate

        # Load the pre-trained ResNet or init new
        if resnet_checkpoint_path:
            original_model = CustomResNet50.load_from_checkpoint(resnet_checkpoint_path, num_classes=num_classes)
        else:
            original_model = CustomResNet50(num_classes=num_classes)

        self.feature_extractor = ModifiedResNet50(original_model)

        # Sanity: we must have stats if we normalized inducing_points
        if feat_mu is None or feat_std is None:
            raise ValueError("feat_mu and feat_std must be provided when normalizing inducing points.")

        # Register as buffers so they move with .to(device) and save in checkpoints
        self.register_buffer("feat_mu",  feat_mu.detach().clone())
        self.register_buffer("feat_std", feat_std.detach().clone())

        # GP components
        self.gp_model = GPClassifier(inducing_points)
        self.likelihood = BernoulliLikelihood()
        # num_data will be set in setup() after datamodule is ready
        self.mll = VariationalELBO(self.likelihood, self.gp_model, num_data=None)

        # (Optional) allow tensor core mixed matmul on newer GPUs
        try:
            torch.set_float32_matmul_precision('medium')
        except Exception:
            pass

    def forward(self, x):
        features, _ = self.feature_extractor(x)
        features = (features - self.feat_mu) / self.feat_std  # normalize like inducing
        return self.gp_model(features)

    def training_step(self, batch, batch_idx):
        inputs, labels = batch
        labels = labels.float()
        output = self(inputs)
        loss = -self.mll(output, labels)

        # Accuracy during training
        probs = torch.sigmoid(output.mean)
        preds = (probs >= 0.5).float()
        acc = accuracy_score(
            labels.detach().cpu().numpy(),
            preds.detach().cpu().numpy()
        )

        # Log both loss and acc
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_accuracy', acc, prog_bar=True)

        return loss


    def validation_step(self, batch, batch_idx):
        inputs, labels = batch
        labels = labels.float()
        output = self(inputs)
        loss = -self.mll(output, labels)

        # Accuracy
        probs = torch.sigmoid(output.mean)
        preds = (probs >= 0.5).float()
        acc = accuracy_score(labels.detach().cpu().numpy(), preds.detach().cpu().numpy())

        self.log('val_loss', loss, prog_bar=True)
        self.log('val_accuracy', acc, prog_bar=True)
        # (No print; keep logs clean)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam([
            {'params': self.feature_extractor.classifier.parameters(), 'lr': 1e-4},
            {'params': self.gp_model.parameters(), 'lr': 1e-2},
        ])
        return optimizer

    def setup(self, stage=None):
        # Set num_data for the ELBO using the training dataset size
        if stage in ('fit', None) and self.trainer is not None and self.trainer.datamodule is not None:
            train_dl = self.trainer.datamodule.train_dataloader()
            try:
                num_data = len(train_dl.dataset)
            except AttributeError:
                # Fallback in case dataset is a wrapper
                num_data = 0
            if num_data <= 0:
                raise ValueError("Could not determine num_data for VariationalELBO.")
            self.mll.num_data = num_data


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # Distributed env defaults (harmless if single process)
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29501'

    # Device selection
    accelerator = 'gpu' if torch.cuda.is_available() else 'cpu'
    devices = 1  # set >1 to actually use multi-GPU

    # -------------------------------------------------------------------------
    # Combined dataset directories (train + val) across generators
    # (Uses your datamodule which already skips unreadable images silently)
    # -------------------------------------------------------------------------
    train_dirs = [
        "/mnt/FAST_STORE/Gen_image/stable_diffusion/imagenet_ai_0424_sdv5/train",
        "/mnt/FAST_STORE/Gen_image/vqdm/imagenet_ai_0419_vqdm/train",
        "/mnt/FAST_STORE/Gen_image/midjourney/imagenet_midjourney/train",
        "/mnt/FAST_STORE/Gen_image/glide/imagenet_glide/train",
        "/mnt/FAST_STORE/Gen_image/BIGGAN/imagenet_ai_0419_biggan/train",
    ]
    val_dirs = [
        "/mnt/FAST_STORE/Gen_image/stable_diffusion/imagenet_ai_0424_sdv5/val",
        "/mnt/FAST_STORE/Gen_image/vqdm/imagenet_ai_0419_vqdm/val",
        "/mnt/FAST_STORE/Gen_image/midjourney/imagenet_midjourney/val",
        "/mnt/FAST_STORE/Gen_image/glide/imagenet_glide/val",
        "/mnt/FAST_STORE/Gen_image/BIGGAN/imagenet_ai_0419_biggan/val",
    ]

    # DataModule for combined directories (your implementation)
    data_module = ImageNetDataModuleMultiple(
        train_dirs=train_dirs,
        val_dirs=val_dirs,
        batch_size=256,
        num_workers=os.cpu_count() // 2
       
    )
    data_module.setup()
    print("setting up data finished")
    print("\n=== Dataset composition check ===")
    for i, dset in enumerate(data_module.train_dataset.datasets):
        tag = os.path.basename(os.path.dirname(dset.root))  # e.g. "imagenet_ai_0424_sdv5"
        generator = os.path.basename(os.path.dirname(os.path.dirname(dset.root)))  # e.g. "stable_diffusion"
        print(f"Train subset {i}: {generator}/{tag} → {len(dset)} samples")

    for i, dset in enumerate(data_module.val_dataset.datasets):
        tag = os.path.basename(os.path.dirname(dset.root))
        generator = os.path.basename(os.path.dirname(os.path.dirname(dset.root)))
        print(f"Val subset {i}:   {generator}/{tag} → {len(dset)} samples")
    print("=================================\n")


    # -------------------------------------------------------------------------
    # ResNet checkpoint (feature extractor)
    # -------------------------------------------------------------------------
    resnet_checkpoint_path = '../checkpoints/multiple_resnet50-epoch=59.ckpt'  # adjust if needed
    num_classes = 1  # binary (AI vs Nature)

    # -------------------------------------------------------------------------
    # Prepare inducing points (stratified sampling across the train loader)
    # -------------------------------------------------------------------------
    num_inducing_points= 512
    inducing_features_path = "inducing_features_combined_dataset.pt"

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if os.path.exists(inducing_features_path):
        print(f"Loading inducing points from {inducing_features_path}")
        inducing_data = torch.load(inducing_features_path, map_location='cpu')
        all_inducing_features, all_labels = inducing_data['features'], inducing_data['labels']
    else:
        print("Inducing points not found, generating and saving from training loader...")
        all_inducing_features = []
        all_labels = []

        # Load the original model and modified feature extractor
        original_model = CustomResNet50.load_from_checkpoint(resnet_checkpoint_path, num_classes=num_classes).to(device)
        modified_model = ModifiedResNet50(original_model).to(device)
        modified_model.eval()

        # Extract features from training loader (your datamodule already skips bad images)
        with torch.no_grad():
            for inputs, labels in tqdm(data_module.train_dataloader(), desc="Extracting Inducing Features"):
                inputs = inputs.to(device)
                labels = labels.to(device)
                features, _ = modified_model(inputs)
                all_inducing_features.append(features.detach().cpu())
                all_labels.append(labels.detach().cpu())

        all_inducing_features = torch.cat(all_inducing_features, dim=0)  # [N, D]
        all_labels = torch.cat(all_labels, dim=0).long()                  # [N]
        torch.save({'features': all_inducing_features, 'labels': all_labels}, inducing_features_path)
        print(f"Inducing points saved to {inducing_features_path}")

    # Stratified sampling: half from each class (adjust if class imbalance)
    class_0_indices = (all_labels == 0).nonzero(as_tuple=True)[0].tolist()
    class_1_indices = (all_labels == 1).nonzero(as_tuple=True)[0].tolist()

    if len(class_0_indices) == 0 or len(class_1_indices) == 0:
        raise RuntimeError("One of the classes has zero samples in the training set.")

    num_class_0 = min(num_inducing_points // 2, len(class_0_indices))
    num_class_1 = min(num_inducing_points - num_class_0, len(class_1_indices))

    # If still short, pad from the other class
    if num_class_0 + num_class_1 < num_inducing_points:
        deficit = num_inducing_points - (num_class_0 + num_class_1)
        if len(class_0_indices) - num_class_0 >= deficit:
            num_class_0 += deficit
        elif len(class_1_indices) - num_class_1 >= deficit:
            num_class_1 += deficit
        else:
            print("Not enough samples to meet requested inducing points; reducing M.")
            num_inducing_points = num_class_0 + num_class_1

    sampled_indices = random.sample(class_0_indices, num_class_0) + \
                      random.sample(class_1_indices, num_class_1)

    inducing_points = all_inducing_features[sampled_indices].to(device)  # [M, D]
    before = inducing_points.size(0)
    inducing_points = torch.unique(inducing_points, dim=0)   # remove exact duplicate rows
    after = inducing_points.size(0)
    print(f"[DKL] Inducing points: {before} -> {after} after dedup")

    # --- Normalize inducing features & keep stats for runtime normalization ---
    with torch.no_grad():
        feat_mu  = inducing_points.mean(0, keepdim=True)                   # [1, D]
        feat_std = inducing_points.std(0, keepdim=True).clamp_min(1e-6)    # [1, D]
        inducing_points = (inducing_points - feat_mu) / feat_std

    # We’ll pass stats to the LightningModule; buffers will move with the module
    feat_mu_for_model  = feat_mu.squeeze(0).cpu()
    feat_std_for_model = feat_std.squeeze(0).cpu()


    # -------------------------------------------------------------------------
    # Instantiate the DKL model
    # -------------------------------------------------------------------------
    model = DKLModel(
        num_classes=num_classes,
        inducing_points=inducing_points,
        resnet_checkpoint_path=resnet_checkpoint_path,
        checkpoint_path=None,
        feat_mu=feat_mu_for_model,
        feat_std=feat_std_for_model,
    )

    # -------------------------------------------------------------------------
    # Logging & checkpointing
    # -------------------------------------------------------------------------
    logger = TensorBoardLogger('tb_logs', name='dkl_model_combined')
    checkpoint_callback = ModelCheckpoint(
        save_top_k=-1,
        every_n_epochs=5,
        dirpath='../checkpoints/',
        filename='dkl_model_v1_combined_dataset-{epoch:02d}',
        save_weights_only=False,
    )

    # -------------------------------------------------------------------------
    # Trainer: use DDP only if devices > 1
    # -------------------------------------------------------------------------
    strategy = None
    trainer_kwargs = dict(
    max_epochs=21,
    devices=devices,
    accelerator=accelerator,
    logger=logger,
    callbacks=[checkpoint_callback],
    log_every_n_steps=50,
    num_sanity_val_steps=0,
    )

    if accelerator == 'gpu' and devices > 1:
        trainer_kwargs['strategy'] = DDPStrategy(find_unused_parameters=True, process_group_backend='gloo')

    trainer = pl.Trainer(**trainer_kwargs)
    # -------------------------------------------------------------------------
    # Train
    # -------------------------------------------------------------------------
    trainer.fit(model, datamodule=data_module)
