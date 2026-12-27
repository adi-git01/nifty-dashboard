import sys,os,warnings; warnings.filterwarnings("ignore")
sys.dont_write_bytecode=True
import numpy as np,pandas as pd
pd.set_option("display.width",230); pd.set_option("display.max_columns",50)
R="/home/user/nifty-dashboard"; D="/tmp/valstudy/valbt/data"
sys.path.insert(0,R)
