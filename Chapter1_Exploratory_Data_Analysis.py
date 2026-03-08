# Importing the necessary libraries 
from pathlib import Path 
import pandas as pd
import numpy as np
import scipy as sc
import wquantiles
from statsmodels import robust
import matplotlib.pyplot as plt
import seaborn as sns
import os  
# Raeding the murder data
mur_path=Path(r'.\corr_data\state.csv')
mur_df=pd.read_csv(mur_path,index_col='Abbreviation')
# Mean of population
mur_df['Population'].mean() 
# Median of population 
mur_df['Population'].median()
# Trimmed mean of population 
sc.stats.trim_mean(mur_df['Population'],0.1)  # sdrops 10% at each end
# Computing the weighted mean and median
mur_df.columns
# Calculating the weighted mean 
np.average(mur_df['Murder.Rate'],weights=mur_df['Population']) 
# Calculating the weighted median 
wquantiles.median(mur_df['Murder.Rate'],weights=mur_df['Population'])

# Calculating the standart deviation of the population column from the dataframe
mur_df['Population'].std()
# To calculate the interquantile range (IQR); the quantile function can be used
mur_df['Population'].quantile(0.75)-mur_df['Population'].quantile(0.25)
# Calculating MAD using statsmodels package
robust.scale.mad(mur_df['Population'])  
# To calculate the quantiles of the data we can use the quantile method
mur_df['Murder.Rate'].quantile([0.05,0.25,0.5,0.75,0.95])
# Boxplots from the data using Pandas
(mur_df['Population']/1_000_000).plot(kind='box',ylabel="Population in Millions")
# pandas cut creates Series that maps values into the segments
quantiles=pd.cut(mur_df['Population'],10)
quantiles.value_counts().sort_index(ascending=False)# looking at the number of values in each quantile 
# Histogram for frequency table visualization
# x axis shows the bins; the y axis the number of values
ax=(mur_df['Population']/1_000_000).plot.hist(bins=10, title="Population in Millions")
# bins used to specify the number of bins
# creating a density plot=> histogram's approximation 
fig,axes=plt.subplots()
mur_df['Murder.Rate'].plot.hist(density=True, xlim=[0,12], bins=range(1,12),ax=axes)
mur_df['Murder.Rate'].plot.density(ax=axes)
# Visualizing the categorical data
del_path=Path(r".\corr_data\dfw_airline.csv")
del_flights=pd.read_csv(del_path)
# Creating the bar plot
fig,axes=plt.subplots()
del_flights.T.plot.bar(legend=False,ax=axes)
axes.set_ylabel('Counts')
axes.set_xlabel('Categories')

# The sp path 
sp_path=Path(r"C:\Users\User\OneDrive\Dokumente\Python Projects\Practical Statistics for Data Science\corr_data\sp500data.csv")
sp2_path=Path(r"C:\Users\User\OneDrive\Dokumente\Python Projects\Practical Statistics for Data Science\corr_data\sp500_sectors.csv")
sp_data=pd.read_csv(sp_path)
sp_sector=pd.read_csv(sp2_path)
sp_data=sp_data.set_index('Unnamed: 0')
sp_data=sp_data[sp_data.index>'2012_07_01']
# Selecting the ETF companies from the data frame
etfs=sp_sector[sp_sector['sector']=='etf']['symbol']
sp_data1=sp_data.loc[:,etfs]
sns.heatmap(sp_data1.corr(),vmax=1,vmin=-1,cmap='coolwarm')
# Creating a scatter plot of correlation between ATT and Verizon 
ax=sp_data.plot.scatter(x='T',y='VZ',figsize=(4,4),marker='$\u25EF$')
ax.set_ylabel('Verzion (VZ)')
ax.set_xlabel('ATT (T)')

# Creating a hexagonal plot 
kc_housing=Path(r"C:\Users\User\OneDrive\Dokumente\Python Projects\Practical Statistics for Data Science\corr_data\kc_tax.csv")
kc_tax=pd.read_csv(kc_housing)
kc_tax.dropna(inplace=True)
kc_tax.head()
# Filtering the data
kc_tax0=kc_tax.loc[(kc_tax.TaxAssessedValue<750000)&(kc_tax.SqFtTotLiving>100)&(kc_tax.SqFtTotLiving<3500),:]
kc_tax0.shape
# Using dataframe method hexbin we can create a hexagonal plot 
ax=kc_tax0.plot.hexbin(x="SqFtTotLiving",y="TaxAssessedValue",gridsize=30,figsize=(8,8)) 
ax.set_xlabel("Finished square feet",size=18)
ax.set_ylabel("Tax-Assessed Value",size=18) 
# Creating a counter plot 
sns.kdeplot(x=kc_tax0['SqFtTotLiving'],y=kc_tax0['TaxAssessedValue'])  

# Multiple categorical variables
p_loan=Path(r"C:\Users\User\OneDrive\Dokumente\Python Projects\Practical Statistics for Data Science\corr_data\lc_loans.csv")
loan=pd.read_csv(p_loan)
crosstab=loan.pivot_table(index="grade",columns="status",aggfunc=lambda x: len(x), margins=True) # Adding margins would create the All aggregated column 
df=crosstab.loc['A':'G',:].copy()
df.loc[:,'Charged Off':'Late']=df.loc[:,'Charged Off':'Late'].div(df['All'],axis=0)
df['All']=df['All']/sum(df['All'])

# Categorical and Numeric Data: Creating multiple boxplots 
airl_p=Path(r"C:\Users\User\OneDrive\Dokumente\Python Projects\Practical Statistics for Data Science\corr_data\airline_stats.csv")
airl=pd.read_csv(airl_p)
airl.head()
ax=airl.boxplot(by='airline',column='pct_carrier_delay',grid=False)
ax.set_ylabel("Daily percent of delayed flights")
ax.set_xlabel('')
# Building violin plots using the built-in seaborn method
ax=sns.violinplot(x=airl['airline'],y=airl['pct_carrier_delay'],inner='quartile',color='white')
ax.set_xlabel('')
ax.set_ylabel('Daily percent of delayed flies')

# Looking at the taxation versus the assessed taxes 
zip_codes = [98188, 98105, 98108, 98126]
kc_t=kc_tax0.loc[kc_tax0['ZipCode'].isin(zip_codes),:] 

def hexbin(x,y,color,**kwargs):
    cmap=sns.light_palette(color,as_cmap=True)
    plt.hexbin(x,y,gridsize=25,cmap=cmap,**kwargs)
g=sns.FacetGrid(kc_t,col='ZipCode',col_wrap=2)
g.map(hexbin,'SqFtTotLiving','TaxAssessedValue',extent=[0, 3500, 0, 700000])
g.set_axis_labels('Finished Square Fit','Assessed Tax Amount')
g.set_titles('Zip code {col_name:.0f}') 

