from tkinter import *
import tkinter
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt
from tkinter.filedialog import askopenfilename
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.naive_bayes import BernoulliNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.svm import SVC
from keras.utils.np_utils import to_categorical
from keras.models import Sequential
from keras.layers import Dense, Dropout, Activation
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from PIL import Image, ImageTk
main = tkinter.Tk()
main.title("An Experimental Study for Software Quality Prediction with Machine Learning Methods")
screen_width = main.winfo_screenwidth()
screen_height = main.winfo_screenheight()

# Set window size to full screen
main.geometry(f"{screen_width}x{screen_height}")

global filename
global X, Y
global X_train, X_test, y_train, y_test
global dataset
accuracy = []
precision = []
recall = []
fscore = []
global X, Y
global X_train, X_test, y_train, y_test

def plotPerColumnDistribution(df, nGraphShown, nGraphPerRow):
    nunique = df.nunique()
    df = df[[col for col in df if nunique[col] > 1 and nunique[col] < 50]] # For displaying purposes, pick columns that have between 1 and 50 unique values
    nRow, nCol = df.shape
    columnNames = list(df)
    nGraphRow = (nCol + nGraphPerRow - 1) / nGraphPerRow
    plt.figure(num = None, figsize = (6 * nGraphPerRow, 8 * nGraphRow), dpi = 80, facecolor = 'w', edgecolor = 'k')
    for i in range(min(nCol, nGraphShown)):
        plt.subplot(nGraphRow, nGraphPerRow, i + 1)
        columnDf = df.iloc[:, i]
        if (not np.issubdtype(type(columnDf.iloc[0]), np.number)):
            valueCounts = columnDf.value_counts()
            valueCounts.plot.bar()
        else:
            columnDf.hist()
        plt.ylabel('counts')
        plt.xticks(rotation = 90)
        plt.title(f'{columnNames[i]} (column {i})')
    plt.tight_layout(pad = 1.0, w_pad = 1.0, h_pad = 1.0)
    plt.show()

def uploadDataset():
    global filename
    global dataset
    filename = filedialog.askopenfilename(initialdir="Dataset")
    pathlabel.config(text=filename)
    text.delete('1.0', END)
    text.insert(END,filename+" loaded\n\n");
    dataset = pd.read_csv(filename)
    text.insert(END,str(dataset.head))
    plotPerColumnDistribution(dataset, 40, 5)

def preprocess():
    text.delete('1.0', END)
    global X, Y
    fig, ax = plt.subplots()
    sns.lineplot(data=dataset.isnull().sum())
    fig.autofmt_xdate() 
    dataset.fillna(0, inplace = True)
    cols = ['QualifiedName','Name','Complexity','Coupling','Size','Lack of Cohesion']
    le = LabelEncoder()
    dataset[cols[0]] = pd.Series(le.fit_transform(dataset[cols[0]].astype(str)))
    dataset[cols[1]] = pd.Series(le.fit_transform(dataset[cols[1]].astype(str)))
    dataset[cols[2]] = pd.Series(le.fit_transform(dataset[cols[2]].astype(str)))
    dataset[cols[3]] = pd.Series(le.fit_transform(dataset[cols[3]].astype(str)))
    dataset[cols[4]] = pd.Series(le.fit_transform(dataset[cols[4]].astype(str)))
    dataset[cols[5]] = pd.Series(le.fit_transform(dataset[cols[5]].astype(str)))
    Y = dataset.values[:,2]
    dataset.drop(['Complexity'], axis = 1,inplace=True)
    X = dataset.values
    X = normalize(X)
    text.insert(END,str(X)+"\n")
    plt.show()
    
def featureSelection():
    global X, Y
    text.delete('1.0', END)
    global X_train, X_test, y_train, y_test
    text.insert(END,"Total features found in dataset before applying feature selection algorithm = "+str(X.shape[1])+"\n")
    pca = PCA(n_components = 30)
    X = pca.fit_transform(X)
    text.insert(END,"Total features found in dataset after applying feature selection algorithm  = "+str(X.shape[1])+"\n")
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
    text.insert(END,"Total records found in dataset are : "+str(X.shape[0])+"\n")
    text.insert(END,"Total records used to train machine learning algorithms are : "+str(X_train.shape[0])+"\n")
    text.insert(END,"Total records used to test machine learning algorithms are  : "+str(X_test.shape[0])+"\n")
    plt.figure(figsize=(75,75))
    sns.heatmap(dataset.corr(), annot = True)
    plt.show()
    
def runML():
    text.delete('1.0', END)
    global X_train, X_test, y_train, y_test
    accuracy.clear()
    precision.clear()
    fscore.clear()
    recall.clear()

    cls = BernoulliNB(binarize=0.0)
    cls.fit(X_train, y_train)
    predict = cls.predict(X_test) 
    p = precision_score(y_test, predict,average='macro') * 100
    r = recall_score(y_test, predict,average='macro') * 100
    f = f1_score(y_test, predict,average='macro') * 100
    a = accuracy_score(y_test,predict)*100
    text.insert(END,'Bernoulli Naive Bayes Accuracy  : '+str(a)+"\n")
    text.insert(END,'Bernoulli Naive Bayes Precision : '+str(p)+"\n")
    text.insert(END,'Bernoulli Naive Bayes Recall    : '+str(r)+"\n")
    text.insert(END,'Bernoulli Naive Bayes FMeasure  : '+str(f)+"\n\n")
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)

    cls = DecisionTreeClassifier()
    cls.fit(X_train, y_train)
    predict = cls.predict(X_test) 
    p = precision_score(y_test, predict,average='macro') * 100
    r = recall_score(y_test, predict,average='macro') * 100
    f = f1_score(y_test, predict,average='macro') * 100
    a = accuracy_score(y_test,predict)*100
    text.insert(END,'Decision Tree Accuracy  : '+str(a)+"\n")
    text.insert(END,'Decision Tree Precision : '+str(p)+"\n")
    text.insert(END,'Decision Tree Recall    : '+str(r)+"\n")
    text.insert(END,'Decision Tree FMeasure  : '+str(f)+"\n\n")
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)

    cls = RandomForestClassifier()
    cls.fit(X_train, y_train)
    predict = cls.predict(X_test) 
    p = precision_score(y_test, predict,average='macro') * 100
    r = recall_score(y_test, predict,average='macro') * 100
    f = f1_score(y_test, predict,average='macro') * 100
    a = accuracy_score(y_test,predict)*100
    text.insert(END,'Random Forest Accuracy  : '+str(a)+"\n")
    text.insert(END,'Random Forest Precision : '+str(p)+"\n")
    text.insert(END,'Random Forest Recall    : '+str(r)+"\n")
    text.insert(END,'Random Forest FMeasure  : '+str(f)+"\n\n")
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)

    cls = LogisticRegression()
    cls.fit(X_train, y_train)
    predict = cls.predict(X_test) 
    p = precision_score(y_test, predict,average='macro') * 100
    r = recall_score(y_test, predict,average='macro') * 100
    f = f1_score(y_test, predict,average='macro') * 100
    a = accuracy_score(y_test,predict)*100
    text.insert(END,'Logistic Regression Accuracy  : '+str(a)+"\n")
    text.insert(END,'Logistic Regression Precision : '+str(p)+"\n")
    text.insert(END,'Logistic Regression Recall    : '+str(r)+"\n")
    text.insert(END,'Logistic Regression FMeasure  : '+str(f)+"\n\n")
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)

    cls = BaggingClassifier(base_estimator=SVC(), n_estimators=1, random_state=0)
    cls.fit(X_test, y_test)
    predict = cls.predict(X_test) 
    p = precision_score(y_test, predict,average='macro') * 100
    r = recall_score(y_test, predict,average='macro') * 100
    f = f1_score(y_test, predict,average='macro') * 100
    a = accuracy_score(y_test,predict)*100
    text.insert(END,'Bagging Classifier Accuracy  : '+str(a)+"\n")
    text.insert(END,'Bagging Classifier Precision : '+str(p)+"\n")
    text.insert(END,'Bagging Classifier Recall    : '+str(r)+"\n")
    text.insert(END,'Bagging Classifier FMeasure  : '+str(f)+"\n\n")
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)

    cls = GradientBoostingClassifier()
    cls.fit(X_test, y_test)
    predict = cls.predict(X_test) 
    p = precision_score(y_test, predict,average='macro') * 100
    r = recall_score(y_test, predict,average='macro') * 100
    f = f1_score(y_test, predict,average='macro') * 100
    a = accuracy_score(y_test,predict)*100
    text.insert(END,'Gradient Boosting Accuracy  : '+str(a)+"\n")
    text.insert(END,'Gradient Boosting Precision : '+str(p)+"\n")
    text.insert(END,'Gradient Boosting Recall    : '+str(r)+"\n")
    text.insert(END,'Gradient Boosting FMeasure  : '+str(f)+"\n\n")
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)

def runCNN():
    global X, Y
    Y1 = to_categorical(Y)
    X_train1, X_test1, y_train1, y_test1 = train_test_split(X, Y1, test_size=0.2)
    cnn_model = Sequential()
    cnn_model.add(Dense(512, input_shape=(X_train.shape[1],)))
    cnn_model.add(Activation('relu'))
    cnn_model.add(Dropout(0.3))
    cnn_model.add(Dense(512))
    cnn_model.add(Activation('relu'))
    cnn_model.add(Dropout(0.3))
    cnn_model.add(Dense(6))
    cnn_model.add(Activation('softmax'))
    cnn_model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    acc_history = cnn_model.fit(X_test1, y_test1, epochs=10, validation_data=(X_test1, y_test1))
    print(cnn_model.summary())
    predict = cnn_model.predict(X_test1)
    predict = np.argmax(predict, axis=1)
    testY = np.argmax(y_test1, axis=1)
    acc_history = acc_history.history
    acc_history = acc_history['accuracy']
    acc = acc_history[9] * 100

    p = precision_score(testY, predict,average='macro') * 100
    r = recall_score(testY, predict,average='macro') * 100
    f = f1_score(testY, predict,average='macro') * 100
    text.insert(END,'CNN Accuracy  : '+str(acc)+"\n")
    text.insert(END,'CNN Precision : '+str(p)+"\n")
    text.insert(END,'CNN Recall    : '+str(r)+"\n")
    text.insert(END,'CNN FMeasure  : '+str(f)+"\n\n")
    accuracy.append(acc)
    precision.append(p)
    recall.append(r)
    fscore.append(f)


def Prediction():
    global cls, categories,pca

    filename = filedialog.askopenfilename(initialdir="TestData")
    text.delete('1.0', END)
    text.insert(END, f'{filename} Loaded\n')
    dataset = pd.read_csv(filename)
    
    dataset.fillna(0, inplace = True)
    cols = ['QualifiedName','Name','Coupling','Size','Lack of Cohesion']
    le = LabelEncoder()
    dataset[cols[0]] = pd.Series(le.fit_transform(dataset[cols[0]].astype(str)))
    dataset[cols[1]] = pd.Series(le.fit_transform(dataset[cols[1]].astype(str)))
    dataset[cols[2]] = pd.Series(le.fit_transform(dataset[cols[2]].astype(str)))
    dataset[cols[3]] = pd.Series(le.fit_transform(dataset[cols[3]].astype(str)))
    dataset[cols[4]] = pd.Series(le.fit_transform(dataset[cols[4]].astype(str)))
    Y = dataset.values[:,2]
    X = dataset.values
    X = normalize(X)
    X = pca.fit_transform(X)
  
    predict = cls.predict(X)   
    predict = predict.astype(int)
    # Iterate through each row of the dataset and print its corresponding predicted outcome
    text.insert(END, f'Predicted Outcomes for each row:\n')
    for index, row in dataset.iterrows():
        # Get the prediction for the current row
        prediction = predict[index]
        
         # Map predicted index to its corresponding label using unique_labels_list
        predicted_outcome = categories[prediction]
        
        # Print the current row of the dataset followed by its predicted outcome
        text.insert(END, f'Row {index + 1}: {row.to_dict()} - Predicted Outcome: {predicted_outcome}\n\n\n\n\n')


def graph():
    df = pd.DataFrame([['Naive Bayes','Precision',precision[0]],['Naive Bayes','Recall',recall[0]],['Naive Bayes','F1 Score',fscore[0]],['Naive Bayes','Accuracy',accuracy[0]],
                       ['Decision Tree','Precision',precision[1]],['Decision Tree','Recall',recall[1]],['Decision Tree','F1 Score',fscore[1]],['Decision Tree','Accuracy',accuracy[1]],
                       ['Random Forest','Precision',precision[2]],['Random Forest','Recall',recall[2]],['Random Forest','F1 Score',fscore[2]],['Random Forest','Accuracy',accuracy[2]],
                       ['Logistic Regression','Precision',precision[3]],['Logistic Regression','Recall',recall[3]],['Logistic Regression','F1 Score',fscore[3]],['Logistic Regression','Accuracy',accuracy[3]],
                       ['Bagging Classifier','Precision',precision[4]],['Bagging Classifier','Recall',recall[4]],['Bagging Classifier','F1 Score',fscore[4]],['Bagging Classifier','Accuracy',accuracy[4]],
                       ['Gradient Boosting','Precision',precision[5]],['Gradient Boosting','Recall',recall[5]],['Gradient Boosting','F1 Score',fscore[5]],['Gradient Boosting','Accuracy',accuracy[5]],
                       ['CNN','Precision',precision[6]],['CNN','Recall',recall[6]],['CNN','F1 Score',fscore[6]],['CNN','Accuracy',accuracy[6]],
                      ],columns=['Parameters','Algorithms','Value'])
    df.pivot("Parameters", "Algorithms", "Value").plot(kind='bar')
    plt.show()
    
# Set Background Image
def setBackground():
    global bg_photo
    image_path = r"quality_img.jpg" # Update with correct image path
    bg_image = Image.open(image_path)
    bg_image = bg_image.resize((screen_width, screen_height), Image.LANCZOS)
    #bg_image = bg_image.resize((900, 600), Image.LANCZOS)
    bg_photo = ImageTk.PhotoImage(bg_image)
    bg_label = Label(main, image=bg_photo)
    bg_label.place(relwidth=1, relheight=1)

setBackground()    


def show_admin_buttons():
    # Clear ADMIN-related buttons
    clear_buttons()
    # Add ADMIN-specific buttons
    tk.Button(main, text="Upload Dataset", command=uploadDataset, font=font1).place(x=330, y=550)
    tk.Button(main, text="Preprocess Dataset", command=preprocess, font=font1).place(x=500, y=550)  
    tk.Button(main, text="Features Selection Algorithms", command=featureSelection, font=font1).place(x=700, y=550)
    tk.Button(main, text="Run Machine Learning Algorithms", command=runML, font=font1).place(x=950, y=550)
    tk.Button(main, text="Run CNN Algorithm", command=runCNN, font=font1).place(x=1250, y=550)
    tk.Button(main, text="Comparison Graph", command=graph, font=font1).place(x=1050, y=600)
    
    
   # tk.Button(main, text="Accuracy & Loss Graph", command=graph, font=font1).place(x=1350, y=550)

def show_user_buttons():
    # Clear USER-related buttons
    clear_buttons()
    # Add USER-specific buttons
    tk.Button(main, text="Prediction", command=Prediction, font=font1).place(x=1050, y=550)

def clear_buttons():
    # Remove all buttons except ADMIN and USER
    for widget in main.winfo_children():
        if isinstance(widget, tk.Button) and widget not in [admin_button, user_button]:
            widget.destroy()


font = ('times', 15, 'bold')
title = Label(main, text='An Experimental Study for Software Quality Prediction with Machine Learning Methods')
title.config(bg='brown', fg='white')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=5,y=5)

font1 = ('times', 13, 'bold')
ff = ('times', 12, 'bold')

# ADMIN and USER Buttons (Always visible)
font1 = ('times', 12, 'bold')
admin_button = tk.Button(main, text="ADMIN", command=show_admin_buttons, font=font1, width=20, height=2, bg='LightBlue')
admin_button.place(x=50, y=550)

user_button = tk.Button(main, text="USER", command=show_user_buttons, font=font1, width=20, height=2, bg='LightGreen')
user_button.place(x=50, y=650)

"""font1 = ('times', 13, 'bold')
uploadButton = Button(main, text="Upload Dataset", command=uploadDataset)
uploadButton.place(x=50,y=100)
uploadButton.config(font=font1)"""  

pathlabel = Label(main)
pathlabel.config(bg='brown', fg='white')  
pathlabel.config(font=font1)           
pathlabel.place(x=600,y=100)

"""processButton = Button(main, text="Preprocess Dataset", command=preprocess)
processButton.place(x=350,y=100)
processButton.config(font=font1)

fsButton = Button(main, text="Features Selection Algorithms", command=featureSelection)
fsButton.place(x=50,y=150)
fsButton.config(font=font1)

mlButton = Button(main, text="Run Machine Learning Algorithms", command=runML)
mlButton.place(x=350,y=150)
mlButton.config(font=font1)

cnnButton = Button(main, text="Run CNN Algorithm", command=runCNN)
cnnButton.place(x=50,y=200)
cnnButton.config(font=font1)

graphButton = Button(main, text="Comparison Graph", command=graph)
graphButton.place(x=350,y=200)
graphButton.config(font=font1)"""



font1 = ('times', 12, 'bold')
text=Text(main,height=20,width=140)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=50,y=120)
text.config(font=font1)


main.config(bg='brown')
main.mainloop()
