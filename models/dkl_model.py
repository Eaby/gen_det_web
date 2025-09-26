# models/dkl_model.py
from __future__ import annotations
import torch
import pytorch_lightning as pl
import gpytorch
from gpytorch.likelihoods import BernoulliLikelihood
from gpytorch.mlls import VariationalELBO
from gpytorch.models import ApproximateGP
from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy
from sklearn.metrics import accuracy_score

from resnet_train import CustomResNet50  # your existing def

class ModifiedResNet50(torch.nn.Module):
    def __init__(self, original_model):
        super().__init__()
        self.base_model = original_model.base_model
        self.classifier = original_model.classifier

    def forward(self, x):
        x = self.base_model(x)      # [B, 2048]
        features = x
        logits = self.classifier(x) # [B,1]
        return features, logits

class GPClassifier(ApproximateGP):
    def __init__(self, inducing_points: torch.Tensor):
        variational_distribution = CholeskyVariationalDistribution(inducing_points.size(0))
        variational_strategy = VariationalStrategy(
            self, inducing_points, variational_distribution, learn_inducing_locations=True
        )
        super().__init__(variational_strategy)
        self.mean_module  = gpytorch.means.ZeroMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x):
        mean_x  = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

class DKLModel(pl.LightningModule):
    def __init__(
        self,
        num_classes: int,
        inducing_points: torch.Tensor,
        learning_rate: float = 1e-3,
        resnet_checkpoint_path: str | None = None,
        checkpoint_path: str | None = None,
    ):
        super().__init__()
        # Save hparams so load_from_checkpoint knows how to re-create this module
        # Note: we do NOT store the actual tensor in hparams; Lightning can’t serialize it there.
        self.save_hyperparameters(
            {"num_classes": num_classes, "learning_rate": learning_rate,
             "resnet_checkpoint_path": resnet_checkpoint_path}
        )

        # Feature extractor (same as training)
        if resnet_checkpoint_path:
            original_model = CustomResNet50.load_from_checkpoint(resnet_checkpoint_path)
        else:
            original_model = CustomResNet50()
        self.feature_extractor = ModifiedResNet50(original_model)

        # GP model + likelihood + ELBO
        self.gp_model   = GPClassifier(inducing_points)
        self.likelihood = BernoulliLikelihood()
        self.mll        = VariationalELBO(self.likelihood, self.gp_model, num_data=None)

    def forward(self, x):
        features, _ = self.feature_extractor(x)
        return self.gp_model(features)

    # The bits below are only used during training, harmless to keep for inference.
    def training_step(self, batch, batch_idx):
        inputs, labels = batch
        labels = labels.float()
        output = self(inputs)
        loss = -self.mll(output, labels)
        self.log('train_loss', loss)
        return loss

    def validation_step(self, batch, batch_idx):
        inputs, labels = batch
        labels = labels.float()
        output = self(inputs)
        loss = -self.mll(output, labels)
        probs = torch.sigmoid(output.mean)
        preds = (probs >= 0.5).float()
        acc = accuracy_score(labels.cpu().numpy(), preds.cpu().numpy())
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_accuracy', acc, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam([
            {'params': self.feature_extractor.classifier.parameters(), 'lr': 1e-4},
            {'params': self.gp_model.parameters(), 'lr': 1e-2},
        ])

    def setup(self, stage=None):
        # Optional during training; ignored at inference
        try:
            if stage in ('fit', None):
                self.mll.num_data = len(self.trainer.datamodule.train_dataloader().dataset)
        except Exception:
            pass
