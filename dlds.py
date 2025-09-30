from transformers import AutoTokenizer, AutoModelForCausalLM

import requests
from huggingface_hub import configure_http_backend
def backend_factory() -> requests.Session:
    session = requests.Session()
    session.verify = False
    return session

configure_http_backend(backend_factory=backend_factory)

model_name = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
local_dir = "/rm_eaby/000_CG_LatestGUI_DeepDetect/generative_detector_webui/deepseek-8b"  # your custom path

# Download and save into local_dir
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

tokenizer.save_pretrained(local_dir)
model.save_pretrained(local_dir)
