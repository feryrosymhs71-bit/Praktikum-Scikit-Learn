import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

# LOAD DATA DENGAN BENAR
with open('C:\\Users\\ADVAN\\PyCharmMiscProject\\DATA.pickle', 'rb') as f:
    data_dict = pickle.load(f)

data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

print("Jumlah data:", len(data))

# Split dataset
x_train, x_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.1,
    shuffle=True,   # bukan "suffle"
    stratify=labels
)

# Train model
model = RandomForestClassifier()
model.fit(x_train, y_train)

# Evaluasi
y_predict = model.predict(x_test)
score = accuracy_score(y_predict, y_test)

print('{}% of samples were classified correctly'.format(score*100))
print("Label kelas:", model.classes_)

# Simpan model
with open('C:\\Users\\ADVAN\\PyCharmMiscProject\\model.p', 'wb') as f:
    pickle.dump(model, f)