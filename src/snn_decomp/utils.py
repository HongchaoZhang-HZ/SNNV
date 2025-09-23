"""
Essential utilities and imports for the SNN decomposition package.
"""

from typing import Dict, List, Tuple, Optional, Any
from collections import OrderedDict

import torch
import torch.nn as nn
import numpy as np

import snntorch as snn
from snntorch import Leaky, Synaptic, Alpha
from snntorch import utils as snn_utils