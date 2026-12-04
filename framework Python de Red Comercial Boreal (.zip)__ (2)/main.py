import argparse
from boreal import Pipeline
from boreal.config import Config
from boreal.generate_sample_data import save_sample_data

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--input');parser.add_argument('--output',default='output');parser.add_argument('--horizon',type=int,default=3);parser.add_argument('--test-months',type=int,default=6)
    parser.add_argument('--recursive-min-train',type=int,default=18)
    parser.add_argument('--recursive-step',type=int,default=3)
    parser.add_argument('--skip-recursive-backtest',action='store_true')
    a=parser.parse_args();source=a.input or str(save_sample_data('data/ventas_demo.csv'))
    print(Pipeline(Config(horizon=a.horizon,test_months=a.test_months,recursive_min_train=a.recursive_min_train,recursive_step=a.recursive_step,enable_recursive_backtest=not a.skip_recursive_backtest)).run(source,a.output).to_string(index=False))
