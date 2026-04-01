import torch

def load_data(data_dir: str):



def instruction_target_direction(instruction: str):
    """
    Parse instruction into body-frame direction target.
    Returns:
        target: [x, y, z, yaw]
        mask: active dimensions constrained by instruction
    """
    text = instruction.lower()
    target = torch.zeros((4,))
    mask = torch.zeros((4,))

    has_left = "left" in text
    has_right = "right" in text
    has_front = any(k in text for k in ["front", "forward", "ahead", "straight"])
    has_back = any(k in text for k in ["back", "backward", "behind", "retreat", "away"])
    has_up = any(k in text for k in ["up", "ascend", "rise"])
    has_down = any(k in text for k in ["down", "descend", "lower", "land"])
    has_turn = any(k in text for k in ["turn", "rotate"])

    angle_deg = GRPORewardScorer._extract_angle_degree(text)
    angle = torch.tensor(angle_deg * torch.pi / 180.0, device=device, dtype=dtype)

    x_sign = 0.0
    y_sign = 0.0
    if has_front:
        x_sign = 1.0
    elif has_back:
        x_sign = -1.0
    if has_left:
        y_sign = 1.0
    elif has_right:
        y_sign = -1.0

    if x_sign != 0.0 and y_sign != 0.0:
        target[0] = x_sign * torch.cos(angle)
        target[1] = y_sign * torch.sin(angle)
        mask[0] = True
        mask[1] = True
    elif x_sign != 0.0:
        target[0] = x_sign
        mask[0] = True
    elif y_sign != 0.0:
        target[1] = y_sign
        mask[1] = True

    if (not bool(mask[0])) and any(
        k in text for k in ["approach", "move to", "navigate to", "go to", "travel to", "pass", "through", "progress past"]
    ):
        target[0] = 1.0
        mask[0] = True

    if has_up:
        target[2] = 1.0
        mask[2] = True
    elif has_down:
        target[2] = -1.0
        mask[2] = True

    if has_turn:
        if has_left:
            target[3] = 1.0
            mask[3] = True
        elif has_right:
            target[3] = -1.0
            mask[3] = True

    return target, mask

def 

if 