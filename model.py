from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier


class Model:
    def __init__(self, trainX, trainY, testX, testY):
        self.trainX = trainX
        self.trainY = trainY
        self.testX = testX
        self.testY = testY

    def svmModel(self):
        model = SVC()
        model.fit(self.trainX, self.trainY)
        predict = model.predict(self.testX)
        print(accuracy_score(self.testY, predict))

    def knnModel(self):
        model = KNeighborsClassifier()
        model.fit(self.trainX, self.trainY)
        predict = model.predict(self.testX)
        print(accuracy_score(self.testY, predict))

