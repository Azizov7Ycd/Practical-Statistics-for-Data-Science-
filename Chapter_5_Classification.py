# Importing the necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns
from sklearn.naive_bayes import MultinomialNB
from pathlib import Path
from  sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression 
import statsmodels.api as sm  
import statsmodels.formula.api as smf 
from sklearn.metrics import confusion_matrix 
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

# Using Naive Bayes Classifier to modulate the outcome of the loan 
loan_data=pd.read_csv(r'.\corr_data\loan_data.csv')
loan_data=loan_data.drop(columns='Unnamed: 0')
predictors = ['purpose_', 'home_', 'emp_len_']
target='status'
# Building Naive Bayes getting one-hot encoding of the variables 
X=pd.get_dummies(loan_data[predictors],prefix_sep='',prefix='')
y=loan_data[target]
# Creating a Naive Bayes model
model=MultinomialNB(alpha=0.01)
res=model.fit(X,y)  # Сначала независимые переменные потом цель 
# Deriving the conditional probabilities
res.feature_log_prob_ 


# Using the last value for testing 
new_loan=loan_data.iloc[145:146,:]
new_loan=pd.get_dummies(new_loan[predictors],prefix_sep='',prefix='')  # Converting the values to predict into dummy variables
# Reindexing test data to align it to the train data
new_loan=new_loan.reindex(labels=X.columns,axis=1,fill_value=False) 
# Scikit_learn has 2 prediction modes for classificational problems predict and predict_proba
print('The predicted class',model.predict(new_loan))
probabilities=pd.DataFrame(model.predict_proba(new_loan),columns=loan_data[target].unique()) 
print('predicted probabilities \n', probabilities)

# Using LDA implementation in Python 
loan3000=pd.read_csv(r'.\corr_data\loan3000.csv')
loan3000=loan3000.set_index('Unnamed: 0')
# loan3000.head()
loan3000.outcome=loan3000.outcome.astype('category') 
# Taking the predictor and target values for the modulation 
predictors = ['borrower_score', 'payment_inc_ratio']
target=['outcome']
loan3000.outcome
# Applying LDA from the model 
lda_model=LinearDiscriminantAnalysis()
res=lda_model.fit(loan3000[predictors],loan3000[target]) 
pd.DataFrame(res.scalings_,index=predictors) # descriminator weights measure this variable importance 
# Creating a dataframe containing the predicted probabilities for the classes
prob=pd.DataFrame(res.predict_proba(loan3000[predictors]),columns=res.classes_)  
prob.head()
# Using scaling and center to determine decision boundary 
center=np.mean(res.means_,axis=0)  # Taking the mean of two classes' means in 2D
slope=- res.scalings_[0]/res.scalings_[1] # scalings_ are projection vectors 
intercept=center[1]-center[0]*slope # determining the line intercept b=y-kx
# payment inc rtio for borrower_score of 0 and 20
x_0=(0-intercept)/slope
x_20=(20-intercept)/slope
# Concatenating the probability of getting the default class
loan3000=loan3000.reset_index(drop=True)
lda_df=pd.concat([loan3000,prob['default']],axis=1)
# Plotting the scatterplot showing the class separation 
fig,ax=plt.subplots(figsize=(4,4))
g=sns.scatterplot(x='borrower_score',y='payment_inc_ratio',hue='default',data=lda_df,ax=ax,legend=False,palette=sns.diverging_palette(240,10,n=9,as_cmap=True))
ax.set_ylim(0,20)
ax.set_xlim(0.15,0.8)
ax.plot((x_0,x_20),(0,20),linewidth=3) 
# Implementing logistic regression 
# The regularization is applied in logistic regression to prevent overfitting 
loan_data.head()
predictors=['payment_inc_ratio', 'purpose_', 'home_', 'emp_len_','borrower_score']
target='outcome'
# Reference encoding of the variables
X=pd.get_dummies(loan_data[predictors],drop_first=True,prefix='',prefix_sep='',columns=['purpose_','home_','emp_len_'])
y=loan_data[target] 
# Creating a logistic regression model
# Regularization is used automatically with logistic regression; C is inverse of regularization parameter lambda
logis_model=LogisticRegression(C=1e4,l1_ratio=0,solver='liblinear')
logis_model.fit(X,y)
# Classes known to the model
logis_model.classes_
logis_model.coef_ # coefficients of logistic regression 
# .predict() and predict_proba() for predicting classes and probabilities respectively 
# Creating a dataframe with the predicted probabilities
loan_data['outcome']=loan_data['outcome'].astype('category')
pred=pd.DataFrame(logis_model.predict_proba(X),columns=loan_data['outcome'].cat.categories) 

y_numbers=pd.Series([1 if yi=="default" else 0 for yi in loan_data['outcome']],dtype='float') 
# y_numbers=pd.get_dummies(loan_data['outcome'])
model=sm.GLM(y_numbers,X.astype(float).assign(const=1),family=sm.families.Binomial()) 
res=model.fit()
res.summary() 

# Spline model can be applied with logistic regression as well
formula = ('outcome ~ bs(payment_inc_ratio, df=4) + purpose_ + home_ + emp_len_ + bs(borrower_score, df=4)')
model=smf.glm(formula=formula,data=loan_data,family=sm.families.Binomial()) 
results=model.fit()

# Confusion matrix for classificationa models' evaluation 
# Predicting the values
predicted=logis_model.predict(X) 
true_pos=[pred==yi and yi=='default' for pred,yi in zip(predicted,y)]
false_pos=[pred!=yi and yi=='paid off' for pred,yi in zip(predicted,y)]
true_neg=[pred==yi and yi=='paid off' for pred,yi in zip(predicted,y)]
false_neg=[pred!=yi and yi=='default' for pred,yi in zip(predicted,y)]
# Creating a confusion matrix 
conf_matrix=pd.DataFrame([[np.sum(true_pos),np.sum(false_neg)],[np.sum(false_pos),np.sum(true_neg)]],columns=['Y-hat=1','Y-hat=0'],index=['Y=1','Y=0'])
conf_matrix 

# Measuring precision,recall and specifity 
confus_matrix=confusion_matrix(y,logis_model.predict(X))
# Precision  TP/(TP+FP)
pres=confus_matrix[0,0]/sum(confus_matrix[:,0]) 
print(f'Logistic model precision is {pres:.2f}')
# Recall    TP/(TP+FN)
recall=confus_matrix[0,0]/sum(confus_matrix[0,:]) 
print(f'The model recall {recall:.2f}')
# Specifity TN/(TN+FP)
specifity=confus_matrix[1,1]/sum(confus_matrix[1,:])
print(f'The model specifity is {specifity:.2f}')
# Computation using built-in sklearn metrics
precision_recall_fscore_support(y,logis_model.predict(X),labels=['default','paid off']) 

# Creating a ROC curve using built-in scikit-learn function 
fpr,tpr,treshholds=roc_curve(y,logis_model.predict_proba(X)[:,0],pos_label="default")
roc_df=pd.DataFrame({'recall':tpr,'specifity':1-fpr}) 
roc_df.info()

fig,ax=plt.subplots()
ax.plot(roc_df['sensetivity'],roc_df['recall'])
ax.set_ylabel('Recall',fontsize=12)
ax.set_xlabel('Specifity',fontsize=12)
ax.set_xlim(0,1)
ax.set_ylim(0,1)
ax.plot([0,1],[1,0],linestyle='--')  

# Calculating AUC (area under the ROC curve)
print(np.sum(roc_df.recall[:-1]*np.diff(1-roc_df.specifity))) 
print(roc_auc_score([1 if yi=="default" else 0 for yi in y],logis_model.predict_proba(X)[:,0])) 

# Undersampling the less common class for data balancing 
full_data=pd.read_csv(r'.\corr_data\full_train_set.csv')
print('Percentage of defaulted lonas',np.mean([stat=="default" for stat in full_data.outcome]).round(3)) 
# Building logistic regression on this data
predictors = ['payment_inc_ratio', 'purpose_', 'home_', 'emp_len_','dti', 'revol_bal', 'revol_util']
target='outcome'
# Getting training data 
X=pd.get_dummies(full_data[predictors],prefix_sep='',prefix='',drop_first=True)
y=full_data[target]
# Fitting the model and conducting prediction 
model=LogisticRegression(C=1e4,l1_ratio=0,solver='liblinear') 
model.fit(X,y)
print('Predicted defaults',np.mean(model.predict(X)=="default").round(3)) 

# Weighted more rare class for classification 
default_wt=1/(np.mean([res=="default" for res in full_data.outcome])) 
# assigning weights 1/p to the default output 
wt=[default_wt if out=="default" else 1 for out in full_data.outcome] 
weighted_model=LogisticRegression(C=1e4,l1_ratio=0,solver='liblinear')
weighted_model.fit(X,y,sample_weight=wt) 
# Conducting the prediction and looking how many defaults were predicted 
print('precentage of loans predicted as default',np.mean([weighted_model.predict(X)=="default"]).round(3)) 