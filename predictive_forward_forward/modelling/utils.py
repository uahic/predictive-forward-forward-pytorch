import torch
from ..serialization import serialize, deserialize


def clip_fx(x):
    return torch.clip(x, 0.0, 1.0)

def load_config(model_dir):
    return deserialize(f"{model_dir}config.args")

def load_theta_r(model_dir):
    return deserialize(f"{model_dir}rep_params.theta")

def load_theta_g(model_dir):
    return deserialize(f"{model_dir}gen_params.theta")