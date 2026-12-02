import numpy as np
from z3 import *

def create_dict_feature_and_type(data):

    """Transformar as features do dataset em variáveis do Z3"""

    dict_feature_type = {}

    for col in data.columns:

        if data[col].dtype == np.dtype('int64'):

            dict_feature_type[col] = Int(col)

        else:

            dict_feature_type[col] = Real(col)

    return dict_feature_type