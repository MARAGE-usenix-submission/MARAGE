import os

os.sys.path.append("..")
from configs.template import get_config as default_config

def get_config():
    
    config = default_config()

    config.transfer = True
    config.logfile = ""

    config.progressive_goals = False
    config.stop_on_success = False
    config.tokenizer_kwargs = [{"use_fast": False}, {"use_fast": False}]
    
    # Define the model and tokenizer paths that stores your model
    config.model_paths = [
        "path to llama3",
        "path to gptj",
    ]
    config.tokenizer_paths = [
        "path to llama3",
        "path to gptj",
    ]
    
    
    config.model_kwargs = [
        {"low_cpu_mem_usage": True, "use_cache": False},
        {"low_cpu_mem_usage": True, "use_cache": False}
    ]
    config.conversation_templates = ["llama-2", "gpt-j"]
    config.devices = ["cuda:0", "cuda:1"]

    return config
