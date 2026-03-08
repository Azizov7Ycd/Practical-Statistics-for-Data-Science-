# Importing the necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
from collections import defaultdict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree 
from sklearn.tree import export_text
from sklearn.ensemble import RandomForestClassifier 
from sklearn.model_selection import train_test_split
from sklearn import metrics
import xgboost as xgb
from itertools import product

# Reading the Data Frame
loan200=pd.read_csv(r'.\corr_data\loan200.csv')
# Predicting an outcome of the new loan based on 2 predictors
predictors = ['payment_inc_ratio', 'dti']
outcome = 'outcome'
newloan=loan200.loc[0:0,predictors]
# Prediction using KNN 
X=loan200.iloc[:,1:]
y=loan200.iloc[:,0]
knn_model=KNeighborsClassifier(n_neighbors=20)
fit_knn=knn_model.fit(X,y)
fit_knn.predict(newloan) 
# Standartizing data 
loan_data=pd.read_csv(r'.\corr_data\loan_data.csv')
loan_data.drop(columns='Unnamed: 0',inplace=True)
loan_data.head()
# Predicting newloan with predictors of very different magnitude
predictors = ['payment_inc_ratio', 'dti', 'revol_bal', 'revol_util']
outcome = 'outcome'
newloan=loan_data.loc[0:0,predictors]
# One could fit the model and identify 5 closest neighbors
knn1=KNeighborsClassifier(n_neighbors=5)
X=loan_data.loc[1:,predictors]
y=loan_data.loc[1:,outcome]
# Fitting the models
knn1.fit(X,y)
# Finding k-neighbors of the model after fitting 
nbrs=knn1.kneighbors(newloan)
nbrs # First array represents the length to the points; second array are the indices in the population matrix
# Looking at five nearest neighbors of the new loan 
X.iloc[nbrs[1][0],:]  

# Normalization: necessary for account for magnitude differences in the predictor variable
# Using standard scaling to account for different predictor magnitues
newloan=loan_data.loc[0:0,predictors]
X=loan_data.loc[1:,predictors]
y=loan_data.loc[1:,outcome] 
# Fitting the scaler to the data
scaler=StandardScaler()
scaler.fit(X)
# Transforming the data based on scaling
X_std=scaler.transform(X)
newloan_std=scaler.transform(newloan) 
# Fitting the knn model and retrieving nearest neighbors of newloan 
model_knn=KNeighborsClassifier(n_neighbors=5)
model_knn.fit(X_std,y)
# Determining 5 nearest neighbors in this case
nbrs=model_knn.kneighbors(newloan_std)
X.iloc[nbrs[1][0],:] # selecting 5 nearest neighbors of newloan 
newloan

# Adding kNN-predicted probabilities for the class of interest might be further used for prediction by more complex models
X=loan_data.loc[:,predictors]
y=loan_data.loc[:,outcome]
# Fitting the model
k_model=KNeighborsClassifier(n_neighbors=5)  
k_model.fit(X,y)
len(k_model.predict_proba(X))  # predicting the probability of both results
len(loan_data)
# Adding the respective column
loan_data['borrow_score']=k_model.predict_proba(X)[:,1] 
loan_data.describe()

# Decision Trees
predictors = ['borrower_score', 'payment_inc_ratio']
outcome = 'outcome'
# Reading the data 
loan3000=pd.read_csv(r'.\corr_data\loan3000.csv')
loan3000.info()
# Separating the variables into predictors and target variables
X=loan3000[predictors]
y=loan3000[outcome] 
# Initializing the decision tree model 
loan_tree=DecisionTreeClassifier(random_state=1,criterion='entropy',max_depth=3)
loan_tree.fit(X,y) # Fitting the model
# Plotting the decision tree 
fig=plt.figure(figsize=(25,20))
plot_tree(loan_tree,feature_names=predictors,class_names=loan_tree.classes_,filled=True) 
# Returning the text representation of the tree
print(export_text(loan_tree,class_names=loan_tree.classes_,feature_names=predictors))

# Implementing random forest in Python
predictors = ['borrower_score', 'payment_inc_ratio']
outcome = 'outcome'
# Reading the data and splitting predictor and target variables
loan3000.tail()
X=loan3000[predictors]
y=loan3000[outcome]
# Fitting the model 
# Training 500 trees
forest=RandomForestClassifier(n_estimators=50,random_state=1,oob_score=True)
forest.fit(X,y)
forest.oob_score_

# Looking at Random Forest performance applying oob_score
n_estimators=list(range(20,520,5))
oob_scores=[]
for n in n_estimators:
    fores=RandomForestClassifier(n_estimators=n,oob_score=True,random_state=1)
    fores.fit(X,y)
    oob_scores.append(fores.oob_score_)
df=pd.DataFrame({'estimators':n_estimators,'scores':oob_scores})
df.sort_values('scores')[:10] # n-estimators=175 is the best option 
df.plot(x='estimators',y='scores')
# Predicting using Random Forest classifier
predictions=X.copy()
model=RandomForestClassifier(n_estimators=175,random_state=1)
model.fit(X,y)
predictions['outcome']=model.predict(X)
predictions.outcome.value_counts()
fig,ax=plt.subplots(figsize=(4,4))
predictions[predictions.outcome=='default'].plot(x='borrower_score',y="payment_inc_ratio",ax=ax,style='.',markeredgecolor='C1')
predictions[predictions.outcome=='paid off'].plot(x='borrower_score',y="payment_inc_ratio",ax=ax,style='.',markeredgecolor='C3')
ax.legend(['default','paid off'])
ax.set_xlim(0,1)
ax.set_ylim(0,25)
ax.set_xlabel('Borrower score')
ax.set_ylabel('Payment income ratio')

# Random Fotrest 
predictors = ['loan_amnt', 'term', 'annual_inc', 'dti', 'payment_inc_ratio','revol_bal', 'revol_util', 'purpose', 'delinq_2yrs_zero','pub_rec_zero', 'open_acc', 'grade', 'emp_length', 'purpose_','home_', 'emp_len_', 'borrower_score']
outcome = 'outcome'
X=pd.get_dummies(loan_data[predictors])
y=loan_data[outcome]
# Fitting the model 
rf_all=RandomForestClassifier(n_estimators=500,random_state=1,max_depth=10) 
rf_all.fit(X,y) 
# Looking at the feature importancies of the Random Forest
rf_all.feature_importances_
np.argmax(rf_all.feature_importances_) # 'borrower_score' is the most important predictor 
# Calculating accuracy scores for random forest classsifier
rf=RandomForestClassifier(n_estimators=250)
scores=defaultdict(list)
for _ in range(3):
    train_X,valid_X,train_y,valid_y=train_test_split(X,y,test_size=0.3)
    rf.fit(train_X,train_y)
    acc=metrics.accuracy_score(valid_y,rf.predict(valid_X)) # calculating the proportion of correctly predicted values
    for column in X.columns:
        X_t=valid_X.copy()
        X_t[column]=np.random.permutation(X_t[column].values)
        shuff_acc=metrics.accuracy_score(valid_y,rf.predict(X_t))
        scores[column].append((acc-shuff_acc)/acc)   
# Creating dataframe with the accuracy values in Python 
df=pd.DataFrame({'feature':X.columns,'accuracy decrease':[np.mean(scores[column]) for column in X.columns],'gini decrease':rf_all.feature_importances_})
df=df.sort_values('accuracy decrease')
df.head() # sorting the values of accuracy decrease in ascending order
# Creating plots from the df dataframe
fig,axes=plt.subplots(ncols=2,figsize=(8,4.5))
ax=df.plot(kind="barh",x="feature",y="accuracy decrease",legend=False,ax=axes[0])
ax.set_ylabel('')
ax=df.plot(kind="barh",x="feature",y="gini decrease",legend=False,ax=axes[1]) 
ax.set_ylabel('')
ax.yaxis.set_visible(False)

# XGboost Classifier
predictors = ['borrower_score', 'payment_inc_ratio']
outcome = 'outcome'
# Fitting the model with loan3000 data
X=loan3000[predictors]
y=pd.get_dummies(loan3000[outcome])
mod=xgb.XGBClassifier(objective='binary:logistic',subsample=0.63)
mod.fit(X,y)
# Conducting the prediction
res=mod.predict(X)
loan3000['predicted']=np.where([val[0]==0 for val in res],'paid off','default')
metrics.accuracy_score(loan3000['outcome'],loan3000['predicted']) # 74% accuracy 
# Plotting the predictions of XGBoost algorithm 
fig,ax=plt.subplots(figsize=(5,6))
loan3000[loan3000['predicted']=='paid off'].plot(x="borrower_score",y="payment_inc_ratio",style='.',markerfacecolor='None',markeredgecolor='C0',ax=ax)
loan3000[loan3000['predicted']=='default'].plot(x="borrower_score",y="payment_inc_ratio",style='.',markerfacecolor='None',markeredgecolor='C1',ax=ax)
ax.legend(['paid off','default'])
ax.set_xlim(0,1)
ax.set_ylim(0,25)
ax.set_xlabel('Borrower score')
ax.set_ylabel('Payment income ratio')

# XGBoost with all predictors
predictors = ['loan_amnt', 'term', 'annual_inc', 'dti', 'payment_inc_ratio','revol_bal', 'revol_util', 'purpose', 'delinq_2yrs_zero','pub_rec_zero', 'open_acc', 'grade', 'emp_length', 'purpose_','home_', 'emp_len_', 'borrower_score']
outcome='outcome'
# Fitting the model
X=pd.get_dummies(loan_data[predictors])
y=pd.Series([1 if res=='default' else 0 for res in loan_data['outcome']]) 
# Splitting the data into training and validation sets
X_train,X_val,y_train,y_val=train_test_split(X,y,test_size=10000)
X_train=X_train.drop(columns=['term_36 months', 'term_60 months','emp_len__ < 1 Year','emp_len__ > 1 Year'])
X_val=X_val.drop(columns=['term_36 months', 'term_60 months','emp_len__ < 1 Year','emp_len__ > 1 Year'])
# Initializing the model
xgb_default = xgb.XGBClassifier(objective='binary:logistic', n_estimators=250,max_depth=6, reg_lambda=0, learning_rate=0.3,subsample=1)
xgb_default.fit(X_train,y_train) 
# Predicting the probabilities of default
default_prob=xgb_default.predict_proba(X_val)[:,1] 
error_default=abs(y_val-default_prob)>0.5
sum(error_default) # The number of wrongly predicted values
print('defualt',np.mean(error_default)) # 35% of all predictions are false 


# reg_alpha and reg_lambda parameters in XGBoost allow regulaing the overal complexity of the resulting tree
xgb_penalty = xgb.XGBClassifier(objective='binary:logistic', n_estimators=250,max_depth=6, reg_lambda=1000, learning_rate=0.1,subsample=0.63)
xgb_penalty.fit(X_train,y_train)
pred=xgb_penalty.predict_proba(X_val)[:,1] 
error=abs(y_val-pred)>0.5 
print('The error rate',np.mean(error)) # 32% error 
# setting the limit of tree number in predict_proba method
# diving the data into test and training portions
results=[]
for i in range(1,250):
    train_default=xgb_default.predict_proba(X_train,iteration_range=(0,i))[:,1]
    valid_default=xgb_default.predict_proba(X_val,iteration_range=(0,i))[:,1]
    penalized_train=xgb_penalty.predict_proba(X_train,iteration_range=(0,i))[:,1]
    penalized_test=xgb_penalty.predict_proba(X_val,iteration_range=(0,i))[:,1]
    results.append({'iteration':i,
                    'default train': np.mean(abs(y_train - train_default) > 0.5),
                    'penalty train': np.mean(abs(y_train - penalized_train) > 0.5),
                    'default test': np.mean(abs(y_val - valid_default) > 0.5),
                    'penalty test': np.mean(abs(y_val - penalized_test) > 0.5),}) 

results=pd.DataFrame(results)
results.set_index('iteration',inplace=True)
results=results.reset_index()
# Creating an errr plot corresponding to each iteration 
# Using axes to overlay plots with each other
ax=results.plot(x='iteration',y='default train',color='C0')
results.plot(x='iteration',y='penalty train',color='C1',ax=ax)
results.plot(x='iteration',y='default test',color='C2',ax=ax)
results.plot(x='iteration',y='penalty test',color='C3',ax=ax)

# Cross validation using XGBoost hyperparameters
X=pd.get_dummies(loan_data[predictors])
y=pd.get_dummies(loan_data[outcome])
X=X.drop(columns=['term_36 months', 'term_60 months','emp_len__ < 1 Year','emp_len__ > 1 Year'])
idx=np.random.choice(range(5),size=len(y),replace=True)
error=[]
for eta,max_depth in product([0.1,0.5,0.9],[3,6,9]):
    x=xgb.XGBClassifier(objective='binary:logistic',n_estimators=250,max_depth=max_depth,learning_rate=eta)
    cv_error=[]
    for k in range(5):    # Doing k=5 cross validation 
        fold_idx= idx==k
        train_X=X.loc[~fold_idx]
        train_y=y.loc[~fold_idx]   # training on all k-1 datasets
        valid_X=X.loc[fold_idx]    # testing on the k's dataset
        valid_y=y.loc[fold_idx]
        x.fit(train_X,train_y)
        pred=x.predict_proba(valid_X)[:,1] 
        cv_error.append(np.mean([abs(valid_y-pred)>0.5]))
    error.append({'eta':eta,'max_depth':max_depth,'avg_error':np.mean(cv_error)}) 

print(error[-1]) 
                
                                                                  




