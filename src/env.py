import os

# Pretrained backbones (V-JEPA 2.1, DINOv2) are fetched with torch.hub; set TORCH_HOME
# to redirect the hub cache to a location with sufficient disk space.

def get_bool(name: str, default_value: bool | None = None) -> bool:
    true_ = ("true", "1", "t")
    false_ = ("false", "0", "f")
    value: str | None = os.getenv(name, None)
    if value is None:
        if default_value is None:
            raise ValueError(f"Variable `{name}` not set!")
        else:
            value = str(default_value)
    if value.lower() not in true_ + false_:
        raise ValueError(f"Invalid value `{value}` for variable `{name}`")
    return value.lower() in true_


DEBUG = get_bool("DEBUG", False)
