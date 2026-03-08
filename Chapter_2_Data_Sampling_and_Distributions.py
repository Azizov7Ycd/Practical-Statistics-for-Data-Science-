# Importing the necessary libraries 
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path 
import matplotlib.pyplot as plt
from sklearn.utils import resample 
import re 
import scipy.stats
from scipy.stats import poisson
from scipy.stats import expon
# Reading the dataframe
loan=pd.read_csv(r'.\corr_data\loans_income.csv',names=['Income']) 
loan=loan.iloc[1:,:]
loan=pd.to_numeric(loan['Income'])
# Creating a data frame for samples
samp=pd.DataFrame({'income':loan.sample(1000),'type':'Data'}) 
# Dataframe with the mean values for 5 samples
m_05=pd.DataFrame({'income':[loan.sample(5).mean() for _ in range(1000)],'type':'Mean of 5'})
# Dataframe with the mean values for 20 samples
m_20=pd.DataFrame({'income':[loan.sample(20).mean() for _ in range(1000)],'type':'Mean of 20'})  

# Condcatenating the dataframes
results=pd.concat([samp,m_05,m_20]) 
g=sns.FacetGrid(data=results,col='type',col_wrap=1,height=2,aspect=2)
g.map(plt.hist,'income',bins=40,range=[0,200000]) 
g.set_axis_labels('Income','Count')

# Using resample function from scikit-learn to resample the loans income samples
loan=pd.read_csv(r'.\corr_data\loans_income.csv')
loan.rename(columns={'x':'Income'},inplace=True)

results=[]
for nrepeat in range(1000):
    sample=resample(loan)
    results.append(sample.median())
numbers=[re.findall('\d+',str(n)) for n in results]
inc=[z[0] for z in numbers]
res=pd.Series(inc).astype('int64')
print('Bootstrap statistic:')
print(f'original:{loan.median()}')
print(f'bias:{res.mean()-loan.median()}')
print(f'std.error:{res.std()}') 

# Creating QQ plots in Python 
fig,ax=plt.subplots(figsize=(4,4))
norm_sample=np.random.standard_normal(100)
scipy.stats.probplot(norm_sample,plot=ax)

# The majority of real life data belongs to the long-tail distribution 
sp_path=Path(r"C:\Users\User\OneDrive\Dokumente\Python Projects\Practical Statistics for Data Science\corr_data\sp500data.csv")
sp=pd.read_csv(sp_path)
sp['NFLX'] # selecting the column from a dataframe 
nflx=sp.NFLX
log_nflx=np.log(nflx[nflx>0])
nf=np.diff(log_nflx)
# Building the QQ plot
fig,axes=plt.subplots()
scipy.stats.probplot(nf,plot=axes)

# Using scipy.stats to calculate the binomial distribution
# Calculating the probability of 2 successes from 5 trials with the success probability of 0.1 (10%)
scipy.stats.binom.pmf(k=2,n=5,p=0.5) 
# Calculating the probability of at least 2 successes from 5 trials
scipy.stats.binom.cdf(k=2,n=5,p=0.5)

# Calculating Poisson distribution in Python 
# Calculating the possibility of 5 successes by the mean (lambda) of 3
poisson.pmf(k=5,mu=3) # ~10%
poisson.rvs(2,size=100) # this code can be used to modulate Poisson distribution
# the first parameter here is lambda parameter
# to retrieve numbers from the exponential distribution 
expon.rvs(0.2,size=100) 