import numpy as np
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction

text = "51 49 49 52"
bins = OpenVLAForActionPrediction._parse_action_text(text)
print("bins:", bins)

actions = OpenVLAForActionPrediction._dequantize_action(bins)
print("actions:", actions)