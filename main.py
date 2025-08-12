from data import Data
from model import Model

if __name__ == '__main__':
    data = Data()
    model = Model(data.train_x, data.train_y, data.test_x, data.test_y)
    model.svmModel()
