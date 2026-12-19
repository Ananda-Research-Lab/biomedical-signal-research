import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from emg_foundation.historical_features import feature_mav,feature_wl,feature_zc,feature_ssc,feature_ssc_historical,feature_mnf,feature_mdf,feature_mdf_historical,feature_vcf,feature_kurtosis,feature_fr,extract_features,window_features
from emg_foundation.ann_workflow import train_ann
from sklearn.model_selection import train_test_split
class T(unittest.TestCase):
 def test_time(self):
  x=np.array([[0.],[1.],[0.],[-1.]])
  self.assertAlmostEqual(feature_mav(x)[0],.5);self.assertAlmostEqual(feature_wl(x)[0],.75);self.assertAlmostEqual(feature_zc(x)[0],0);self.assertAlmostEqual(feature_ssc(x)[0],.25);self.assertAlmostEqual(feature_ssc_historical(x)[0],.25)
 def test_spectrum(self):
  fs=1024;t=np.arange(1024)/fs;x=np.sin(2*np.pi*64*t)[:,None]
  self.assertAlmostEqual(feature_mnf(x,fs)[0],0,delta=1e-10);self.assertEqual(feature_mdf(x,fs)[0],64);self.assertEqual(feature_mdf_historical(x,fs)[0],504);self.assertLess(feature_vcf(x,fs)[0],500);self.assertGreater(feature_fr(x,fs,50,80)[0],.8)
  with self.assertRaises(ValueError):feature_fr(x,fs,50,600)
 def test_kurt_shape(self):
  self.assertAlmostEqual(feature_kurtosis([[-1],[-1],[1],[1]])[0],-2);self.assertEqual(extract_features(np.arange(20.)).shape,(8,));self.assertEqual(window_features(np.arange(20.),10,10).shape,(2,8))
 def test_ann(self):
  g=np.random.default_rng(9);x=g.normal(size=(80,6));y=np.array([0]*40+[1]*40);x[40:,0]+=1.2;r=train_ann(x,y,seed=9,epochs=2,batch_size=16)
  self.assertEqual(r['split_sizes'],{'train':51,'validation':13,'test':16});self.assertEqual(len(r['y_pred']),16);self.assertTrue(np.isfinite(r['scaler'].mean_).all())
  a,_,ya,_=train_test_split(x,y,test_size=.2,random_state=9,stratify=y)
  fit,_,_,_=train_test_split(a,ya,test_size=.2,random_state=9,stratify=ya)
  np.testing.assert_allclose(r['scaler'].mean_,fit.mean(axis=0))
 def test_invalid(self):
  with self.assertRaises(ValueError):train_ann(np.ones((10,2)),np.zeros(10),epochs=1)
if __name__=='__main__':unittest.main()
