# Loading the necessary librariries 
import pandas as pd
import numpy as np
from pathlib import Path 
import matplotlib.pyplot as plt 
import random 
from scipy import stats
import statsmodels.formula.api as smf
import statsmodels.api as sm 

# Clicks on the sites
sites=pd.read_csv(r'.\corr_data\web_page_data.csv')
sites.groupby('Page').count()
# Using pandas boxplot method to create boxplots for each page versions
ax=sites.boxplot(by="Page",column="Time")
ax.set_ylabel('Session times')
ax.set_xlabel('')
# Calculating the mean time per page
sites.head()
mean_A=sites[sites['Page']=="Page A"]['Time'].mean()
mean_B=sites[sites['Page']=='Page B']['Time'].mean()
mean_B-mean_A  # the difference between the means is 0.357 seconds 

# Creating a function for shuffling the data and then select divide it into 21 and 15 data portions
def null_dist(data,n):
    diff=[]
    for _ in range(n):
        np.random.seed(70)
        data=data.sample(frac=1).reset_index(drop=True) # Resetting the index to default index
        mean_A=data.sample(21).mean()
        mean_B=data.sample(15).mean()
        diff.append(mean_A-mean_B)
    return diff 
# Plotting the histogram of the mean differences between the shuffled samples
mean_diff=null_dist(sites['Time'],1000) 

fig,ax=plt.subplots()
ax.hist(mean_diff,bins=11,rwidth=0.9)
ax.axvline(x=mean_B-mean_A,color='black',lw=2)
# ax.text(50,50,s='Observed\ndifference',bbox={'facecolor':'white'})
ax.set_xlabel('Session time differences (in seconds)')
ax.set_ylabel('Frequency')
# Calculating the percentage employing np.mean() function 
np.mean(mean_diff>(mean_B-mean_A))  # 10.7 % of all data

# Permutation tests could be conducted for the proportion differences as well (not only for mean values)
obs_prop_diff=100*(200/(23739)-182/(22588))
print(f'Observed difference is: {obs_prop_diff:.4f}%')
# obs_prop_diff; difference of 0.0368%

# Writing a function for random shuffling of ones and zeros
def prop_shuffle(n,zeros,ones,sample1,sample2):
    test=[]
    np.random.seed(100)
    for _ in range(n):
        ze=np.array([0 for _ in range(zeros)])
        on=np.array([1 for _ in range(ones)])
        arr=np.concat((ze,on))
        np.random.shuffle(arr)
        p1=np.random.choice(arr,size=sample1,replace=False)
        p2=np.random.choice(arr,size=sample2,replace=False)
        t=((sum(p1)/len(p1))-(sum(p2)/len(p2)))
        test.append(t)
    return test 
# Conducting permutation test and compting the test statistics (proportion)
res=prop_shuffle(10000,45945,382,23739,22588)  
res=100*res
# Creating a histogram with the values
fig,ax=plt.subplots()
ax.hist(res,bins=12,rwidth=0.9) 
ax.set_xlim(-0.025,0.025) 

# Using the code from the book
def perm_fun(x, nA, nB):
    n = nA + nB
    idx_B = set(random.sample(range(n), nB))
    idx_A = set(range(n)) - idx_B
    idx_A=list(idx_A)
    idx_B=list(idx_B)
    return x.loc[idx_B].mean() - x.loc[idx_A].mean()

conversion=[0]*45945
conversion.extend([1]*382)
conversion=pd.Series(conversion)
perm_diffs=[100*perm_fun(conversion,22588,23739) for _ in range(1000)] 
# Creating a plot featuring the histogram of proportion differences 
fig,ax=plt.subplots()
ax.hist(perm_diffs,bins=11,rwidth=0.8)
ax.set_xlim([-0.25,0.25])
ax.set_xticks(np.arange(-0.25,0.30,0.05))
ax.axvline(obs_prop_diff,lw=2,color="black")
ax.set_xlabel('Convertion rate in percents')
ax.set_ylabel('The number of counts')
# Calculating the p-value of the test 
np.mean([obs_prop_diff<perm_diff for perm_diff in perm_diffs]) # 0.316 

# An alternative to the permutation test would be a chi-squared test 
survivors=np.array([[200,23739-200],[180,22588-180]])  # passing the R*C table yo the chi square test 
chi2,p_value,df,_=stats.chi2_contingency(survivors) 
print(f'the p-value of the single-sided test is {p_value/2:.4f}') 

# Conducting the t-test on the data
sites.head()
res=stats.ttest_ind(sites[sites['Page']=='Page A']['Time'],sites[sites['Page']=='Page B']['Time'],equal_var=False)
print(f'The p-value of the single sided t-test is {res.pvalue:.2f}')

# Permutation test in Python 
four_ses=pd.read_csv(r'.\corr_data\four_sessions.csv')
observed_variance=four_ses.groupby('Page').mean().var()[0] 
print('Oberved means',four_ses.groupby('Page').mean().values.ravel())
print(f'Variance {observed_variance:.2f}')

def perm_test(df):
    df=df.copy()
    df["Time"]=np.random.permutation(df["Time"].values)
    return df.groupby('Page').mean().var()[0]
perm_variance=[perm_test(four_ses) for _ in range(3000)]
print('P-value',np.mean([var>observed_variance for var in perm_variance])) 

# Creating the ANOVA table using statsmodels
model=smf.ols('Time~Page',data=four_ses).fit()
aov_table=sm.stats.anova_lm(model)
aov_table  

# Conducting the chi-square test on the headline klick variables
clicks=pd.read_csv(r'.\corr_data\click_rates.csv')
clicks=pd.pivot(data=clicks,columns='Headline',index="Click")
# Using the permutation test to calculate chi-square distribution 
box=[1]*34
box.extend([0]*2966)
random.shuffle(box)

def chi2(observed,expected):
    pearson_residuals=[]
    for row,expect in zip(observed,expected):
        pearson_residuals.append([(observed-expect)**2/expect for observed in row])
    return np.sum(pearson_residuals)
expected_clicks=34/3

# Distribution of chi-square statitstics can be approximated with chi-square distribution 
# The number of degrees of freedom is equal to df=(r-1)*(c-1) and related to the number of rows and columns in the contiguency table
# Using scipy.stats to compute the chi_square test 
chisq,p_value,df,expected=stats.chi2_contingency(clicks)
print(f'The observed chi-square value is {chisq:.3f}')
print(f'The p-value of the chi-square test is {p_value:.3f}') 

# Calculating the sample size is possible if effect size, significance level or power was specified 
effect_size=sm.stats.proportion_effectsize(0.0121,0.011)
analysis=sm.stats.TTestIndPower()
result=analysis.solve_power(effect_size=effect_size,alpha=0.05,power=0.8,alternative='larger')
print('Sample Size: %.3f' %result)

