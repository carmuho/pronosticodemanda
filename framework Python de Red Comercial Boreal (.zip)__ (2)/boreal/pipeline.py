from .config import Config
from .data_loader import DataLoader
from .quality import Quality
from .cleaning import Cleaning
from .Featurebuilder import FeatureBuilder
from .modeling import Modeling
from .reporting import Reporting
from .recursive_backtesting import RecursiveBacktester
class Pipeline:
    def __init__(self,config=None):self.config=config or Config()
    def run(self,source,output='output'):
        raw=DataLoader().load(source);audit=Quality().check(raw)
        clean=Cleaning().run(raw);features=FeatureBuilder().build(clean)
        scores,forecast,actuals=Modeling().run(features,self.config.horizon,self.config.test_months)
        Reporting().save(features,scores,forecast,actuals,audit,output)
        if self.config.enable_recursive_backtest:
            RecursiveBacktester(
                horizons=self.config.recursive_horizons,
                min_train=self.config.recursive_min_train,
                step=self.config.recursive_step
            ).export(features,output)
        return forecast
