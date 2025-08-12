import pandas as pd
from sklearn.model_selection import train_test_split


class Data:
    def __init__(self):
        self.data = pd.read_csv("data/data.csv", index_col=False)
        self.Y = self.data["Class/ASD Traits "]
        self.data = self.data.drop(["Class/ASD Traits ", "Case_No"], axis=1)

        self.train_x = None
        self.test_x = None
        self.train_y = None
        self.test_y = None

        self.convertCategorical()
        self.preprocessing()

    def convertCategorical(self):
        # self.X = pd.DataFrame(self.X)
        self.data["Sex"] = self.data["Sex"].replace(["m", "f"], [0, 1])
        self.data["Jaundice"] = self.data["Jaundice"].replace(["yes", "no"], [0, 1])
        self.data["Family_mem_with_ASD"] = self.data["Family_mem_with_ASD"].replace(["yes", "no"], [0, 1])
        self.data["Who completed the test"] = self.data["Who completed the test"].\
            replace(["Health care professional"], ["Health Care Professional"])
        self.data["Who completed the test"] = self.data["Who completed the test"].replace(
            ["family member", "Health Care Professional", "Self", "Others"], [0, 1, 2, 3])

        self.data["Ethnicity"] = self.data["Ethnicity"].replace(
            ["middle eastern", "White European", "Hispanic", "black", "asian",
             "south asian", "Native Indian", "Others", "Latino", "mixed", "Pacifica"],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

    def preprocessing(self):
        self.train_x, self.test_x, self.train_y, self.test_y = train_test_split(
            self.data.to_numpy(), self.Y.to_numpy())



