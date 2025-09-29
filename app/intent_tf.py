import numpy as np
from tensorflow import keras
from sklearn.feature_extraction.text import TfidfVectorizer

_intents = ["doc","calc","chat"]
_samples=[("what is this project about?","doc"),("where can I find faq","doc"),("what is 12*7","calc"),("add 23 and 89","calc"),("tell me a joke","chat")]
X_text=[s for s,_ in _samples]; y_idx=np.array([_intents.index(l) for _,l in _samples])
_vec=TfidfVectorizer(ngram_range=(1,2),max_features=500); X=_vec.fit_transform(X_text).toarray()
model=keras.Sequential([keras.layers.Input(shape=(X.shape[1],)),keras.layers.Dense(16,activation="relu"),keras.layers.Dense(len(_intents),activation="softmax")])
model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["acc"]); model.fit(X,y_idx,epochs=20,verbose=0)
def predict_intent(text): v=_vec.transform([text]).toarray(); p=model.predict(v,verbose=0)[0]; return _intents[int(np.argmax(p))]
