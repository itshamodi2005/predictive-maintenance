import io
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from hydraulic_benchmark import SENSORS, load_cycles, benchmark

class HydraulicTests(unittest.TestCase):
    def test_parse_measured_format(self):
        profile = np.array([[100,100,0,130,0],[100,100,1,130,0],[100,100,0,130,1]])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"fixture.zip"
            with ZipFile(path,"w") as archive:
                def write(name, array):
                    stream = io.StringIO()
                    np.savetxt(stream,array,delimiter="\t")
                    archive.writestr(name,stream.getvalue())
                write("profile.txt",profile)
                for sensor in SENSORS:
                    width = 600 if sensor.startswith("FS") else 60
                    write(sensor+".txt",np.arange(3*width).reshape(3,width))
            x,y,g = load_cycles(path)
            self.assertEqual(x.shape,(3,35))
            np.testing.assert_array_equal(y,[0,1,0])
            self.assertEqual(g[0],g[2])
            self.assertNotEqual(g[0],g[1])

    def test_grouped_comparison(self):
        rng=np.random.default_rng(42)
        groups=np.repeat(np.arange(50),8)
        y=(groups%2).astype(int)
        x=rng.normal(size=(len(y),5))
        x[:,0]+=2*y
        result=benchmark(x,y,groups)
        self.assertEqual(result["train_cycles"]+result["test_cycles"],len(y))
        self.assertEqual(result["train_groups"]+result["test_groups"],50)
        for metrics in result["models"].values():
            self.assertEqual(sum(map(sum,metrics["confusion_matrix"])),result["test_cycles"])
            self.assertTrue(0<=metrics["average_precision"]<=1)
