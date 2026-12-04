import unittest
import numpy as np
from maintenance import simulate, train, evaluate, predict
class TestMaintenance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model,cls.y,cls.scores,cls.baseline = train()
    def test_reproducibility(self):
        self.assertTrue(simulate().equals(simulate()))
    def test_scores(self):
        self.assertTrue(np.all((self.scores>=0)&(self.scores<=1)))
        self.assertEqual(len(self.y),625)
    def test_threshold(self):
        low=evaluate(self.y,self.scores,.1)
        high=evaluate(self.y,self.scores,.8)
        self.assertGreaterEqual(low["recall"],high["recall"])
        self.assertEqual(low["matrix"].sum(),625)
    def test_prediction(self):
        self.assertTrue(0<=predict(self.model,[75,2.5,1500,120,45])<=1)
        with self.assertRaises(ValueError):
            predict(self.model,[float("nan"),2.5,1500,120,45])
if __name__=="__main__":
    unittest.main()
