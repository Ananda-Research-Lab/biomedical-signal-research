"""ANN workflow adapted from S01; new leakage-safe split/scaling execution."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras


def build_ann(input_features, seed=42):
    keras.utils.set_random_seed(seed)
    model=keras.Sequential()
    model.add(keras.Input(shape=(input_features,)))
    for width in (135,126,126,117,108,99,81,72,64,32,16):
        model.add(keras.layers.Dense(width,activation="relu"))
    model.add(keras.layers.Dense(1,activation="sigmoid"))
    model.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy"])
    return model


def train_ann(features, labels, seed=42, epochs=200, batch_size=50, patience=10, verbose=0):
    x=np.asarray(features,dtype=float);y=np.asarray(labels).reshape(-1)
    if x.ndim!=2 or len(x)!=len(y) or len(y)<10 or not np.isfinite(x).all():
        raise ValueError("invalid feature/label arrays")
    classes,counts=np.unique(y,return_counts=True)
    if len(classes)!=2 or np.min(counts)<5: raise ValueError("need two classes with at least five rows each")
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.2,random_state=seed,stratify=y)
    x_train,x_val,y_train,y_val=train_test_split(x_train,y_train,test_size=.2,random_state=seed,stratify=y_train)
    scaler=StandardScaler().fit(x_train)
    x_train=scaler.transform(x_train);x_val=scaler.transform(x_val);x_test=scaler.transform(x_test)
    model=build_ann(x.shape[1],seed)
    stop=keras.callbacks.EarlyStopping(monitor="val_loss",patience=patience,restore_best_weights=True)
    history=model.fit(x_train,y_train,batch_size=batch_size,epochs=epochs,validation_data=(x_val,y_val),callbacks=[stop],verbose=verbose)
    pred=(model.predict(x_test,verbose=0).reshape(-1)>=.5).astype(int)
    return {"model":model,"scaler":scaler,"history":history.history,"y_test":y_test,"y_pred":pred,
            "confusion_matrix":confusion_matrix(y_test,pred,labels=classes),
            "classification_report":classification_report(y_test,pred,output_dict=True,zero_division=0),
            "split_sizes":{"train":len(y_train),"validation":len(y_val),"test":len(y_test)},
            "parameters":{"seed":seed,"epochs":epochs,"batch_size":batch_size,"patience":patience,"hidden_units":[135,126,126,117,108,99,81,72,64,32,16]}}
