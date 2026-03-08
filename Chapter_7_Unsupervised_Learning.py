# Importing the necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import CCA
from sklearn.cluster import KMeans
import seaborn as sns
import prince 
from collections import Counter
from sklearn.mixture import GaussianMixture 
from scipy.cluster.hierarchy import linkage 
from scipy.cluster.hierarchy import dendrogram
from scipy.cluster.hierarchy import fcluster
from sklearn.preprocessing import StandardScaler
# Reading the stocks data
stocks=pd.read_csv(r'.\corr_data\sp500data.csv',usecols=['CVX','XOM'])
pcs=PCA(n_components=2)
pcs.fit(stocks)
loadings=pd.DataFrame(pcs.components_,columns=stocks.columns)
# Drawing plot for the principal components
fig,ax=plt.subplots()
ax.scatter(x='XOM',y='CVX',alpha=0.3,data=stocks)
ax.axline(xy1=(0,0),slope=(loadings.loc[0,'CVX']/loadings.loc[0,'XOM']),color='C4',linestyle='--')
ax.axline(xy1=(0,0),slope=(loadings.loc[1,'CVX']/loadings.loc[1,'XOM']),color='C4',linestyle='--') 
ax.set_ylim(-3.5,3.5)
ax.set_xlim(-3.5,3.5)
ax.set_xlabel('XOM',size=14)
ax.set_ylabel('CVX',size=14)

# Creating a screeplot for the PCA 
stocks_full=pd.read_csv(r'corr_data\sp500data.csv')
stocks_full.head()
stocks_full=stocks_full.set_index('Unnamed: 0') 
syms=sorted(['AAPL', 'MSFT', 'CSCO', 'INTC', 'CVX', 'XOM', 'SLB', 'COP','JPM', 'WFC', 'USB', 'AXP', 'WMT', 'TGT', 'HD', 'COST'])
# Filtering the data so that it contains stocks newer than 2011 from certain stock types
top_sp=stocks_full.loc[stocks_full.index>='2011-01-01',syms]
# Fitting a PCA plot on the data
sp_pca=PCA()
sp_pca.fit(top_sp) 

# expalined_variance_ parameter allows us to determine the variance for each of the components
explained_var=pd.DataFrame(sp_pca.explained_variance_) 
# Plotting 10 most important principle components
ax=explained_var.head(10).plot(kind="bar",legend=False,figsize=(4,4)) 
ax.set_ylabel('The eigenvalau')
ax.set_xlabel('Component')

# sc_pca.components_ 
# selecting 6 rows (principal components) and all columns (predictor weights)
loading=pd.DataFrame(sp_pca.components_[0:5,:],columns=top_sp.columns)
loading.head() # Head of the dataframe 
maxPC=1.01*np.max(np.max(np.abs(loading)))
maxPC # The magnitude of the maximal projection on one of the axis 

fig,axes=plt.subplots(5,1,figsize=(5,5),sharex=True)
for i,ax in enumerate(axes):
       pc_loadings=loading.iloc[i,:]  # Selecting weights corresponding to a principle component
       colors=['C0' if w>0 else 'C1' for w in pc_loadings] # adjusting colors if the weights (projections) are positive or negative
       ax.axhline(color='#888888')
       pc_loadings.plot(kind="bar",ax=ax,color=colors)
       ax.set_ylabel(f'P{i+1}')
       ax.set_ylim(-maxPC,maxPC) 

# Correspondence analysis
housetasks=pd.read_csv(r'.\corr_data\housetasks.csv')
housetasks.head()
ca=prince.MCA(n_components=2)
ca.fit(housetasks) 
# ca.plot(data=housetasks,x_component=0,y_component=1)

# k-means clustering 
sp500_px=pd.read_csv(r'.\corr_data\sp500data.csv') 
sp500_px=sp500_px.set_index('Unnamed: 0')
df=sp500_px.loc[sp500_px.index>='2011-01-01',['XOM','CVX']]
# Conducting k-means classification 
kmeans=KMeans(n_clusters=4)
kmeans.fit(df)
# labels_ attribute enables returning labels of the data points
df['clusters']=kmeans.labels_
df.value_counts('clusters')
# Centers of the clusters
centers=pd.DataFrame(kmeans.cluster_centers_,columns=['XOM','CVX'])
centers['clust']=centers.index
# Plotting scatterplot with k-mean clustering 
fig,ax=plt.subplots(figsize=(5,5))
ax=sns.scatterplot(x='XOM',y='CVX',data=df,hue='clusters',style='clusters',ax=ax,palette='Set1')
ax.set_xlim(-3,3)
ax.set_ylim(-3,3)
centers.plot(kind='scatter',s=50,x='XOM',y='CVX',ax=ax,color='black')

# Using different parameters in k-means clusterisation 
syms = sorted(['AAPL', 'MSFT', 'CSCO', 'INTC', 'CVX', 'XOM', 'SLB', 'COP','JPM', 'WFC', 'USB', 'AXP', 'WMT', 'TGT', 'HD', 'COST'])
top_sp=sp500_px.loc[sp500_px.index>='2011-01-01',syms]
top_sp.head()
kmeans=KMeans(n_clusters=5,max_iter=400,n_init=20) 
kmeans.fit(top_sp)
# Using Counter object from the default library to count the number of points per cluster
class_num=Counter(kmeans.labels_) 
class_num
# Creating a dataframe with the cluster centers
centers=pd.DataFrame(kmeans.cluster_centers_,columns=syms) 
centers.head()
# Creting a visualization conveying the means of each cluster
fig,axes=plt.subplots(5,1,figsize=(5,5),sharex=True)
for i,ax in enumerate(axes):
       cen=centers.loc[i,:]
       colors=['C0' if val>0 else'C1' for val in cen]
       maxPC=1.01*np.max(np.abs(cen))
       cen.plot(kind='bar',ax=ax,color=colors)
       ax.set_ylabel(f'Center {i+1}')
       ax.axhline(color='#888888')
       ax.set_ylim(-maxPC,maxPC)
# Creating elbow plot to determine the most effective k clustering constant 
# Inertia: the sum of squared distances from the points to the nearest cluster centers; as a single number
inertia=[]
for n_clus in range(2,16):
       kmeans=KMeans(n_clusters=n_clus,random_state=0).fit(top_sp)
       inertia.append(kmeans.inertia_/n_clus)   # dividing the sum of squared errors/the number of clusters

inertias=pd.DataFrame({'n_clusters':range(2,16),'inertias':inertia})
ax=inertias.plot(y='inertias',x='n_clusters')
ax.set_ylabel('Total sum of squared distances')
ax.set_xlabel('The number of clusters')
ax.set_ylim(0,1.1*np.max(inertia))
ax.legend().set_visible(False)

# Hierarchical clustering
# Need to transpose the data so that the target data is rows
syms1 = ['AAPL', 'AMZN', 'AXP', 'COP', 'COST', 'CSCO', 'CVX', 'GOOGL', 'HD','INTC', 'JPM', 'MSFT', 'SLB', 'TGT', 'USB', 'WFC', 'WMT', 'XOM']
df=sp500_px.loc[sp500_px.index>='2011-01-01',syms1].T
Z=linkage(df,method='complete') 
# Plotting the resulting dendrogram 
fig,ax=plt.subplots(figsize=(5,5))
dendrogram(Z,labels=df.index,ax=ax,color_threshold=0)
ax.set_xticklabels(labels=df.index,rotation=90)
ax.set_ylabel('Distance',size=19) 

# using fclust to form flat clusters from hierarchical clustering 
memb=fcluster(Z,4,criterion='maxclust')  # Aggregating data into 4 highest clusters
memb=pd.Series(memb,index=df.index)  # Assigning each company to  one of the four clusters 
for key,item in memb.groupby(memb):    # Grouping by the cluster; iterating through groupby object 
       print(f'{key}:{', '.join(item.index)}')

# Mixture of normals
df=sp500_px.loc[sp500_px.index>='2011-01-01',['XOM','CVX']]
mclust=GaussianMixture(n_components=2)
mclust.fit(df)
# Calculating Bayesian Information Criterion (BIC)
mclust.bic(df) 
# Plotting the resulting clusters 
fig,ax=plt.subplots(figsize=(4,4))
colors=[f'C{i}'for i in mclust.predict(df)] # predicting the class beloging, specifzing colors based on that 
df.plot.scatter(x='XOM',y='CVX',c=colors,ax=ax,alpha=0.5)
ax.set_xlim(-3,3)
ax.set_ylim(-3,3)
# Printing the means_ and covarinace matrices for the groups
print('Means')
print(mclust.means_)
print('Covariances')
print(mclust.covariances_)
# Calculating models with different numbers of distributions
# Measuring BIC in each case
res=[]
covariance_types = ['full', 'tied', 'diag', 'spherical']
for t in covariance_types:
       for i in range(1,9):
              model=GaussianMixture(n_components=i,covariance_type=t)
              model.fit(df)
              res.append({'Covariance type':t,'Distributions':i,'BIC':model.bic(df).round(1)}) 
results=pd.DataFrame(res)
results.head()
results.sort_values('BIC')[:5]
# Creating a line chart of different covariance types and distributions
colors = ['C0', 'C1', 'C2', 'C3']
styles = ['C0-','C1:','C0-.', 'C1--']
fig,ax=plt.subplots(figsize=(5,5))
for i,t in enumerate(covariance_types):
       subset=results.loc[results['Covariance type']==t,:]      # selecting certain rows and all columns
       subset.plot(kind='line',x='Distributions',y='BIC',style=styles[i],ax=ax,label=t) 

# Scaling vaiables for clusterization 
loan_data=pd.read_csv(r'.\corr_data\loan_data.csv')
loan_data.info() 
# Selecting certain columns of default values
columns = ['loan_amnt', 'annual_inc', 'revol_bal', 'open_acc','dti', 'revol_util']
df=loan_data.loc[loan_data.outcome=='default',columns]
df.head() 
# Conducting k-means clustering on the data
kmeans=KMeans(n_clusters=4,random_state=1).fit(df) 
counter=Counter(kmeans.labels_)
counter # the number of points in each cluster
# Creating a df with the cluster centers
centers=pd.DataFrame(kmeans.cluster_centers_,columns=columns)
centers['size']=[Counter(kmeans.labels_)[i] for i in range(4)] 
# Standardtization of the values
scaler=StandardScaler()
df0=pd.DataFrame(scaler.fit_transform(df*1.0),columns=columns)
# Fitting the model on the normalized data
kmeans_norm=KMeans(n_clusters=4,random_state=1).fit(df0)
counts=Counter(kmeans_norm.labels_)
counts # Counting the number of objects for each type
# After scaling the labels become more evenly divided between the classes
# Returning the centers of the data 
centers=pd.DataFrame(scaler.inverse_transform(kmeans_norm.cluster_centers_),columns=columns)
centers  # setting the center in same scale as before normalization 
centers['size']=[Counter(kmeans_norm.labels_)[i] for i in range(4)]
# Dominant Variables 
syms = ['GOOGL', 'AMZN', 'AAPL', 'MSFT', 'CSCO', 'INTC', 'CVX', 'XOM','SLB', 'COP', 'JPM', 'WFC', 'USB', 'AXP', 'WMT', 'TGT', 'HD', 'COST']
top_sp1=sp500_px.loc[sp500_px.index>='2005-01-01',syms]
# Fitting PCA model and looking and the amount of variance explained by each component
model=PCA()
model.fit(top_sp1)
# Plotting the variance explained by each of the principle component
var=pd.DataFrame(model.explained_variance_)
ax=var.head(10).plot(kind='bar',legend=False,figsize=(4,4))
ax.set_xlabel('Component')
# Looking at the data projections on 2 principal components
loadings=pd.DataFrame(model.components_[0:2,:],columns=syms)
loadings.T
# kNN should not be used with categorical variables since they would dominate the clusters
columns = ['dti', 'payment_inc_ratio', 'home_', 'pub_rec_zero']
df=pd.get_dummies(loan_data[columns])
df.head() # the head of the data frame
# Scaling the data
scaler=StandardScaler()
df0=scaler.fit_transform(df)  # standard scaled data
kmeans=KMeans(n_clusters=4,random_state=4).fit(df0)
centers=pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_),columns=df.columns)
