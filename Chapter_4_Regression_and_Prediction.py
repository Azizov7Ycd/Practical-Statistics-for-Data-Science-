# Importing the necessary libraries 
import pandas as pd
import numpy as np
from pathlib import Path 
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from statsmodels.regression.linear_model import OLS
from dmba import AIC_score
from dmba import stepwise_selection 
import statsmodels.formula.api as smf 
from statsmodels.stats.outliers_influence import OLSInfluence
import matplotlib.pyplot as plt
import seaborn as sns 
import statsmodels.api as sm 
from pygam import LinearGAM
from pygam import GAM,s,l

# Using linear regression for Lung Capacity and Dust Exposure estimation 
dust=pd.read_csv(r'.\corr_data\LungDisease.csv')
model=LinearRegression()
model.fit(dust[['Exposure']],dust['PEFR'])  # Need to feed preditor variable as 2D dataframe
print(f'The model intercept {model.intercept_:.2f}')
print(f'The model coeffiecient {model.coef_[0]:.2f}') 
# Predicting the fitted model 
fitted=model.predict(dust[['Exposure']])
residuals=dust['PEFR']-fitted # The difference beween predicted and real values

# Using Multiple Regression on the housing data
housing=pd.read_csv(r'.\corr_data\house_sales.csv',sep='\t')
housing.head()
housing=housing.loc[:,['AdjSalePrice', 'SqFtTotLiving', 'SqFtLot', 'Bathrooms','Bedrooms','BldgGrade']]
# Using columns of the dataframe to predict the AdjSalePrice
predictors=['SqFtTotLiving', 'SqFtLot', 'Bathrooms','Bedrooms','BldgGrade']
target='AdjSalePrice'
housing_lm=LinearRegression()
# Fitting the model with multiple predictor variables
housing_lm.fit(housing[predictors],housing[target])
print(f'The model intercept is {housing_lm.intercept_:.3f}')
for name,coef in zip(predictors,housing_lm.coef_):
    print(f'{name}:{coef:.4f}') 

# Predicting the values using the fitted model 
fitted=housing_lm.predict(housing[predictors])
# Root mean square error
rmse=np.sqrt(mean_squared_error(housing[target],fitted)) 
print(f'Root mean square:{rmse:.4f}')
# Coefficient of determination: R^2
r_2=r2_score(housing[target],fitted) 
print(f'The coefficient of determination {r_2:.4f}')
# Applying multiple linear regression in statsmodels
model=OLS(housing[target],housing[predictors].assign(const=1)) # assigning constant to get the intercept 
results=model.fit()
results.summary() # getting summary of the model 

# Multiple regression of multiple columns from the data frame 
predictors = ['SqFtTotLiving', 'SqFtLot', 'Bathrooms', 'Bedrooms', 'BldgGrade','PropertyType', 'NbrLivingUnits', 'SqFtFinBasement', 'YrBuilt','YrRenovated', 'NewConstruction']
# Reading the housing dataframe 
housing=pd.read_csv(r'.\corr_data\house_sales.csv',sep='\t')
# Dummy endocing: categorical variables into numerical
X=pd.get_dummies(housing[predictors],columns=['PropertyType'],drop_first=True,dtype="int64") 
X['NewConstruction']=[1 if nc else 0 for nc in X['NewConstruction']] 
X.head()
# Adding new variables to the equation 
house_full=OLS(housing['AdjSalePrice'],X.assign(const=1))  
results=house_full.fit() # Fitting the model 
results.summary() 

# Implementing backward-elimination and forward-selection in Python 
y=housing[target]
# Creating a function that returns a fitted model 
def train_model(variables):
    if variables==0:
        return None
    else:
        model=LinearRegression()
        model.fit(X[variables],y)
    return model 
# Scoring the model
def score_model(model,variables):
    if len(variables)==0:
        return AIC_score(y,[y.mean()]*len(y),model,df=1)
    return AIC_score(y,model.predict(X[variables]),model)
 
best_model,best_variables=stepwise_selection(X,train_model,score_model,verbose=True) 

# Weighed linear regression (WLS): lower weights maybe assigned to the less reliable; more variable variables
housing=pd.read_csv(r'.\corr_data\house_sales.csv',sep='\t')
housing['DocumentDate'][:5]
housing['Year']=[int(d.split('-')[0]) for d in housing['DocumentDate']] 
weights=housing.Year-2005
# Computing weighted linear regression using scikit-learn 
predictors=['SqFtTotLiving', 'SqFtLot', 'Bathrooms', 'Bedrooms', 'BldgGrade']
target='AdjSalePrice'
# Calculating WLS
model=LinearRegression()
res=model.fit(housing[predictors],housing[target],sample_weight=housing['Year']) 
print(f'The model intercept is {res.intercept_:4f}')
for pred,coef in zip(predictors,res.coef_):
    print(f'{pred}:{coef:.4f}')

# Dummy variable representation 
housing.PropertyType.value_counts()
# One-hot encoding
pd.get_dummies(housing['PropertyType']).head()
# drop_first will returm P-1 columns; used to avoid multicollinearity
pd.get_dummies(housing['PropertyType'],drop_first=True).head() 
# Usually P-1 categorical levels are used for modelling linear regressions; since the intercept is known and specifying the Pth level would be redundant
predictors = ['SqFtTotLiving', 'SqFtLot', 'Bathrooms', 'Bedrooms', 'BldgGrade', 'PropertyType']
X=pd.get_dummies(housing[predictors],drop_first=True,dtype="int64")
X.head()
hous_lm_factor=LinearRegression()
res=hous_lm_factor.fit(X,housing['AdjSalePrice'])
print(f'Intercept is {res.intercept_:.3f}')
print('Coefficients:')
for name,coef in zip(predictors,res.coef_):
    print(f'{name}:{coef:.3f}') 

# Looking at the zip code values
zip_codes=pd.DataFrame(housing['ZipCode'].value_counts().T)
zip_codes.sort_values(by="count",ascending=False)[:10] 

# Forming the zip code groups using the residuals from the initial model
zip_goups=pd.DataFrame([*pd.DataFrame({'ZipCode':housing['ZipCode'],'residual':housing[target]-res.predict(X),})
                        .groupby(['ZipCode'])
                        .apply(lambda x:{'ZipCode':x.iloc[0,0],'count':len(x),'median_residual':x.residual.median()})
]).sort_values(by='median_residual')
zip_goups['cum_count']=np.cumsum(zip_goups['count'])
zip_goups['ZipGroup']=pd.qcut(zip_goups['cum_count'],5,labels=['Q1','Q2','Q3','Q4','Q5'])
zip_goups.head()
# Joining grouped zip codes
to_join=zip_goups[['ZipCode','ZipGroup']].set_index('ZipCode')
housing=pd.merge(housing,to_join,left_on="ZipCode",right_index=True)
housing['ZipGroup']=housing['ZipGroup'].astype('category') 

#Correlation between the predictor variables
model=LinearRegression()
res=model.fit(X,housing['AdjSalePrice'])
print(f'The intercept of the model:{res.intercept_:.4f}')
print('Coefficients')
for pred,coef in zip(predictors,res.coef_):
    print(f'{pred}:{coef:.4f}') 

# Coefficient for bedrooms is negative; likely due to correlation between bedroom number and house size
# Droping correlated variables makes a regression more easily interpretable
predictors = ['Bedrooms', 'BldgGrade', 'PropertyType', 'YrBuilt']
target='AdjSalePrice'
model=LinearRegression() 
X=pd.get_dummies(housing[predictors],drop_first=True)
res=model.fit(X,housing[target])
X.head()
for coef,pred in zip(res.coef_,predictors):
    print(f'{coef:.4f}:{pred}') 

# Confouding variables should be included in the model 
house=housing.drop(columns=['ZipGroup_x','ZipGroup_y'])
house.head()
predictors = ['SqFtTotLiving', 'SqFtLot', 'Bathrooms', 'Bedrooms', 'BldgGrade', 'PropertyType', 'ZipGroup']
outcome = 'AdjSalePrice'
# Creating dummy representation of categorical columns
X=pd.get_dummies(house[predictors],drop_first=True,dtype="int64")
X.dtypes
model=OLS(house[target],X.assign(const=1)) 
res=model.fit()
res.summary()

# Using regression with interaction terms
# Using statsmodels.formula.api the R like formulas can be created 
# Categorical variables are handled by default
model=smf.ols(formula='AdjSalePrice ~ SqFtTotLiving*ZipGroup + SqFtLot + ' + 'Bathrooms + Bedrooms + BldgGrade + PropertyType',data=house) 
results=model.fit()
results.summary() 

# Outliers in the regression data
house_98105=housing.loc[housing['ZipCode']==98105,] 
# Specifying target and predictor variables
predictors=['SqFtTotLiving', 'SqFtLot', 'Bathrooms', 'Bedrooms', 'BldgGrade']
target='AdjSalePrice'
house_outlier=OLS(house_98105[target],house_98105[predictors].assign(const=1))
res=house_outlier.fit()
res.params # looking at parameters of linear regression model 
# Analyzing the residuals via OLSInfluence
#Using studentized residuals for outlier detection 
influence=OLSInfluence(res)  # applying OLSInfluence on the fitted model 
sresuduals=influence.resid_studentized_internal
sresuduals.idxmin(),sresuduals.min()  # Looking at the idx of the most important residual as well as it's value
# This bigger overestimate from the model is more than 4 standard errors above the regression line
# The outlier point in the original data
outlier=house_98105.loc[sresuduals.idxmin(),:]
print('AdjSalePrice',outlier[target])
print('Predictors',outlier[predictors])
# Creating influence plot for linear regression 
influence=OLSInfluence(res)
fig,ax=plt.subplots(figsize=(5,5))
ax.axhline(2.5,linestyle='--',color='C2')
ax.axhline(-2.5,linestyle='--',color='C2')
ax.scatter(influence.hat_matrix_diag,influence.resid_studentized_internal,s=1000*np.sqrt(influence.cooks_distance[0]),alpha=0.5)
ax.set_xlabel('hat values')
ax.set_ylabel('studentized residuals')

# Creating a plot using seaborn regplot function 
fig,ax=plt.subplots(figsize=(5,5))
sns.regplot(x=res.fittedvalues,y=np.abs(res.resid),scatter_kws={'alpha':0.25},line_kws={'color':'C1'},lowess=True,ax=ax,data=res)
ax.set_xlabel('Predicted values y-hat')
ax.set_ylabel('Absolute residual values') 

# Creating a residual plot in Python 
sm.graphics.plot_ccpr(res,'SqFtTotLiving')

# Polynomial regression 
model_poly=smf.ols(formula='AdjSalePrice ~ SqFtTotLiving + I(SqFtTotLiving**2) + SqFtLot + Bathrooms + Bedrooms + BldgGrade',data=house_98105)
res=model_poly.fit() 
res.summary()
# Spline regression in statsmodels
# Creating knots=df-degree
f='AdjSalePrice~bs(SqFtTotLiving,df=6,degree=3)+SqFtLot + Bathrooms + Bedrooms + BldgGrade'
spline_model=smf.ols(formula=f,data=house_98105)
res=spline_model.fit()
res.summary()

# In Python PyGAM package can be used to fit general additive model 
predictors = ['SqFtTotLiving', 'SqFtLot', 'Bathrooms', 'Bedrooms', 'BldgGrade']
outcome = 'AdjSalePrice'
X=house_98105[predictors].values # Returns a NumPy representation of the given df
y=house_98105[outcome] 
gam=GAM(s(0,n_splines=12)+l(1)+l(2)+l(3)+l(4))
gam.gridsearch(X,y)

