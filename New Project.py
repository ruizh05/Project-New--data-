import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error

import matplotlib.pyplot as plt


#Importing libaries



#------Datacleaning

data = pd.read_csv('New ACC.csv') #Loading the dataset

Y = data['days_in_sheltered'] #Target variable - What we are finding

Features = [
    "animal_type",
    "breed",
    "color",
    "sex_upon_intake",
    "age_upon_intake_(days)", 
    "intake_type",
    "intake_condition",
    "intake_year", 
    "intake_month", 
    "intake_hour", 
    "intake_weekday", 
    "intake_number" 
] #use the intake features to predict the days in sheltered

X = data[Features] #Features - What we are using to predict the target variable

#------Train test split

X_train, X_test, Y_train, Y_test = train_test_split( 
    X, Y,
    test_size=0.20,
    random_state=42,
) 

#------Preprocessing

Categorical_features = [
    "animal_type",
    "breed",
    "color",
    "sex_upon_intake",
    "intake_type",
    "intake_condition",
    "intake_weekday"
] #Categorical features to be encoded

Numerical_features = [
    "age_upon_intake_(days)",
    "intake_year",
    "intake_month",
    "intake_hour",
    "intake_number"
] #Numerical features 

#------Imputing missing values

CatImputer = SimpleImputer(strategy='most_frequent') #Imputer for categorical features

X_Train_Cat = CatImputer.fit_transform(X_train[Categorical_features]) #Imputing categorical features

X_Test_Cat = CatImputer.transform(X_test[Categorical_features]) #Imputing categorical features

NumInmputer = SimpleImputer(strategy='mean') #Imputer for numerical features

X_Train_Num = NumInmputer.fit_transform(X_train[Numerical_features]) #Imputing numerical features

X_Test_Num = NumInmputer.transform(X_test[Numerical_features]) #Imputing numerical features

#------Encoding categorical features

CatEncoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore') #Encoder for categorical features

X_Train_Cat = CatEncoder.fit_transform(X_Train_Cat) #Encoding categorical features

X_Test_Cat = CatEncoder.transform(X_Test_Cat) #Encoding categorical features

#------Combining numerical and categorical features

X_train_P = pd.concat([pd.DataFrame(X_Train_Cat), pd.DataFrame(X_Train_Num)],axis = 1, ignore_index=True)
X_test_P = pd.concat([pd.DataFrame(X_Test_Cat), pd.DataFrame(X_Test_Num)], axis = 1, ignore_index=True)



#------Descision tree model

tuningResults = [] #Saves the results of the tuning process

forgraph = [] #Saves the results of the tuning process for graphing


    #Cross validation to find the best depth and min_samples_split for the decision tree regressor
findbestMaxDepth = 0 #Variable to store the best depth

findbestMinSamplesSplit = 0 #Variable to store the best min_samples_split

bestMAE = float('inf') #Variable to store the best mean absolute error

splitvalues = [2, 15, 30, 45] #Values to test for min_samples_split
depthvalues = [1, 5, 10, 15, 20] #Values to test for max_depth

for depth in depthvalues: ## Goes through depths 1 to 20
    for min_samples_split in splitvalues: #Goes through the specified min_samples_split values
        treeDepth = DecisionTreeRegressor(max_depth = depth, min_samples_split = min_samples_split, random_state=42) #Make a new Decision Tree Regressor with the current depth
        
        scores = cross_val_score(treeDepth, X_train_P, Y_train, cv =5, scoring='neg_mean_absolute_error', n_jobs=-1) #Perform cross validation and get the scores (use deafult 5 folds)

        MAE = -scores.mean() #Calculate the mean absolute error from the scores
        forgraph.append({
            "max_depth": depth,
            "min_samples_split": min_samples_split,
            "MAE": MAE
        }) #Append the current depth and the mean absolute error to the tuning results  

        if MAE < bestMAE: #If the mean absolute error is lower than the best found so far, update the best error and the best depth
            bestMAE = MAE
            findbestMaxDepth = depth
            findbestMinSamplesSplit = min_samples_split
        print("Depth: " + str(depth) + ", Min Samples Split: " + str(min_samples_split) + ", Mean Absolute Error: " + str(MAE)) #Print the current depth and the mean absolute error


print("Best Depth: " 
      + str(findbestMaxDepth) 
      + ", Best Min Samples Split: " 
      + str(findbestMinSamplesSplit)
      + ", Best Mean Absolute Error: " 
      + str(bestMAE)) #Print the best depth and the best mean absolute error


#------Final Decision Tree Model

finalTree = DecisionTreeRegressor( max_depth=findbestMaxDepth, min_samples_split=findbestMinSamplesSplit, random_state=42)

finalTree.fit(X_train_P, Y_train)

treeTestPred = finalTree.predict(X_test_P)

treeTestMAE = mean_absolute_error(Y_test, treeTestPred)

treeTrainPred = finalTree.predict(X_train_P)

treeTrainMAE = mean_absolute_error(Y_train, treeTrainPred)



print("Decision Tree Training MAE:", treeTrainMAE)
print("Decision Tree Test MAE:", treeTestMAE)
print("Decision Tree Cross Validation MAE:", bestMAE)



tuningResults.append({
    "Dataset": "Training",
    "MAE": treeTrainMAE
})


tuningResults.append({
    "Dataset": "Testing", 
    "MAE": treeTestMAE
})

tuningResults.append({
    "Dataset": "Cross Validation",
    "MAE": bestMAE
})


forgraphDF = pd.DataFrame(forgraph)

tuningResultsDF = pd.DataFrame(tuningResults)




#------Linear regression model

linearResults = [] #Store the results of the linear regression model

linearReg = LinearRegression() #Makes a new linear regression model

linearScores = cross_val_score(linearReg,X_train_P,Y_train, cv=5,scoring='neg_mean_absolute_error',n_jobs=1)

linearMAE = -linearScores.mean() # Calculate the mean absolute error from the scores

print("Linear Regression Cross Validation MAE:" + str(linearMAE)) #Print the mean absolute error from the cross validation

linearReg.fit(X_train_P, Y_train)


YTestPred = linearReg.predict(X_test_P)


YTrainPred = linearReg.predict(X_train_P)



linearTestMAE = mean_absolute_error( # Calculate the mean absolute error for the test set
    Y_test, YTestPred
)

linearTrainMAE = mean_absolute_error(Y_train, YTrainPred)


linearResults.append({
    "Dataset": "Training",
    "MAE": linearTrainMAE
})


linearResults.append({
    "Dataset": "Testing",
    "MAE": linearTestMAE })

linearResults.append({
    "Dataset": "Cross Validation",
    "MAE": linearMAE
})



LResult =pd.DataFrame(linearResults)

print("Linear Regression Testing MAE: " + str(linearTestMAE)) #Print the mean absolute error for the testing set

print("Linear Regression Training MAE:" + str(linearTrainMAE)) #Print the mean absolute error for the training set

#----Descsion Model 1 (Depth vs MAE)

depthList = []
depthMAEList = []

for index, row in forgraphDF.iterrows():

    if row["min_samples_split"] == findbestMinSamplesSplit:

        depthList.append(row["max_depth"])

        depthMAEList.append(row["MAE"])

plt.plot(depthList, depthMAEList, marker='o')

plt.title("Decision Tree: Depth vs MAE")
plt.xlabel("Max Depth")
plt.ylabel("Cross Validation MAE (Days)")
plt.xticks(depthvalues)
plt.grid()
plt.tight_layout()
plt.show()

#------Graph 2: Min Samples Split vs MAE

splitList = []

splitMAEList = []

for index, row in forgraphDF.iterrows():

    if row["max_depth"] == findbestMaxDepth:

        splitList.append(row["min_samples_split"])

        splitMAEList.append(row["MAE"])

plt.figure()
plt.plot(splitList, splitMAEList, marker='o')
plt.title("Decision Tree: Min Samples Split vs MAE")
plt.xlabel("Min Samples Split")
plt.ylabel("Cross Validation MAE (Days)")
plt.xticks(splitvalues)
plt.grid()
plt.tight_layout()
plt.show()


#------Graph 3: Cross Validation MAE Comparison

plt.figure()
plt.bar(tuningResultsDF["Dataset"], tuningResultsDF["MAE"])
plt.title("Decision Tree: Training vs Testing vs Cross Validation")
plt.xlabel("Dataset")
plt.ylabel("MAE (Days)")
plt.tight_layout()
plt.show()


#------Graph 4: Linear Regression MAE Comparison

plt.figure()
plt.bar(LResult["Dataset"], LResult["MAE"])
plt.title("Linear Regression: Training vs Testing vs Cross Validation")
plt.xlabel("Dataset")
plt.ylabel("MAE (Days)")
plt.tight_layout()
plt.show()



#------Graph 5: Linear Regression Cross Validation
plt.figure()

plt.plot(range(1, 6), -linearScores,
         marker='o', label="Fold MAE")

plt.axhline(y=linearMAE,
            linestyle='--', label="Average MAE")

plt.title("Linear Regression: 5-Fold Cross Validation")
plt.xlabel("Fold")
plt.ylabel("MAE (Days)")

plt.xticks(range(1, 6))
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()


#------Graph 6: Actual vs Predicted

plt.figure()

plt.scatter(Y_test, YTestPred, alpha=0.3)

plt.plot( [Y_test.min(), Y_test.max()], [Y_test.min(), Y_test.max()], linestyle="--"
)

plt.title("Linear Regression: Actual vs Predicted")
plt.xlabel("Actual Days in Shelter")
plt.ylabel("Predicted Days in Shelter")

plt.grid()
plt.tight_layout()
plt.show()



#Zoom In on the lower range of actual days in shelter


plt.figure()

plt.scatter(Y_test, YTestPred, alpha=0.3)

plt.plot( [Y_test.min(), Y_test.max()], [Y_test.min(), Y_test.max()], linestyle="--"
)

plt.title("Linear Regression: Actual vs Predicted (Zoomed In)")
plt.xlabel("Actual Days in Shelter")
plt.ylabel("Predicted Days in Shelter")


plt.xlim(0, 400)
plt.ylim(0, 200)

plt.grid()
plt.tight_layout()
plt.show()


#------Graph 7: Model Comparison

comparisonDF = pd.DataFrame({
    "Model": ["Decision Tree", "Linear Regression"],
    "Training": [treeTrainMAE, linearTrainMAE],
    "Testing": [treeTestMAE, linearTestMAE],
       "Cross Validation": [bestMAE, linearMAE],
})

comparisonDF.plot(
    x="Model",
    kind="bar",
    rot=0
)

plt.title("Decision Tree vs Linear Regression")
plt.xlabel("Model")
plt.ylabel("MAE (Days)")

plt.tight_layout()
plt.show()

#------Graph 8: Decision Tree Actual vs Predicted

plt.figure()

plt.scatter(Y_test, treeTestPred, alpha=0.3)

plt.plot(
    [Y_test.min(), Y_test.max()],
    [Y_test.min(), Y_test.max()],
    linestyle="--"
)

plt.title("Decision Tree: Actual vs Predicted")
plt.xlabel("Actual Days in Shelter")
plt.ylabel("Predicted Days in Shelter")

plt.grid()
plt.tight_layout()
plt.show()


#-----Zoomed In on the lower range of actual days in shelter

plt.figure()

plt.scatter(Y_test, treeTestPred, alpha=0.3)

plt.plot(
    [Y_test.min(), Y_test.max()],
    [Y_test.min(), Y_test.max()],
    linestyle="--"
)

plt.title("Decision Tree: Actual vs Predicted (Zoomed In)")
plt.xlabel("Actual Days in Shelter")
plt.ylabel("Predicted Days in Shelter")


plt.xlim(0, 400)
plt.ylim(0, 200)

plt.grid()
plt.tight_layout()
plt.show()