import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
class Visualization:
    def plot(self,history,metrics,folder):
        for name,data,x,y,hue,title in [('demanda',history,'mes','unidades','categoria','Demanda por categoria'),('errores',metrics,'categoria','MAE','modelo','Error por modelo')]:
            fig,ax=plt.subplots(figsize=(10,5))
            if name=='demanda':sns.lineplot(data=data,x=x,y=y,hue=hue,ax=ax)
            else:sns.barplot(data=data,x=x,y=y,hue=hue,ax=ax)
            ax.set_title(title);ax.set_xlabel(x);ax.set_ylabel(y);fig.tight_layout();fig.savefig(folder/f'{name}.png');plt.close(fig)
