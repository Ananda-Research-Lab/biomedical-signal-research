import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from emg_foundation.historical_features import feature_mnf_historical,feature_mav,feature_wl,feature_zc,feature_ssc,feature_ssc_historical,feature_mnf,feature_mdf,feature_mdf_historical,feature_vcf,feature_kurtosis,feature_fr,extract_features,window_features
from emg_foundation.ann_workflow import train_ann
from sklearn.model_selection import train_test_split
class T(unittest.TestCase):
 def test_time(self):
  x=np.array([[0.],[1.],[0.],[-1.]])
  self.assertAlmostEqual(feature_mav(x)[0],.5);self.assertAlmostEqual(feature_wl(x)[0],.75);self.assertAlmostEqual(feature_zc(x)[0],0);self.assertAlmostEqual(feature_ssc(x)[0],.25);self.assertAlmostEqual(feature_ssc_historical(x)[0],.25)
 def test_spectrum(self):
  fs=1024;t=np.arange(1024)/fs;x=np.sin(2*np.pi*64*t)[:,None]
  self.assertAlmostEqual(feature_mnf_historical(x,fs)[0],0,delta=1e-10);self.assertEqual(feature_mdf(x,fs)[0],64);self.assertAlmostEqual(feature_mnf(x,fs)[0],64);self.assertLess(feature_vcf(x,fs)[0],500);self.assertGreater(feature_fr(x,fs,50,80)[0],.8)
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


class RegressionTests(unittest.TestCase):
    def test_power_endpoints_and_layout(self):
        for n in (63, 64):
            t = np.arange(n)
            tone = 1.2 * np.cos(2*np.pi*7*t/n)
            # Interior tone power .72 exceeds DC or Nyquist power .49.
            x = np.column_stack((tone + .7, tone - .7))
            if n == 64:
                x[:, 1] = tone + .7 * (-1.)**t
            features = extract_features(x, n).reshape(8, 2)
            np.testing.assert_allclose(features[0], np.mean(abs(x), axis=0))
            np.testing.assert_allclose(features[4], (.72*7 + .49*np.array([0, 32 if n==64 else 0]))/1.21)
            np.testing.assert_equal(features[5], [7, 7])

    def test_historical_bin_order(self):
        # Impulse has equal magnitudes, fourth bin reaches half of eight.
        self.assertEqual(feature_mdf_historical([1]+[0]*7, 8)[0], 3)

    def test_turns(self):
        self.assertEqual(feature_ssc([0, 2, -1, 2, 0])[0], 3/5)
        self.assertEqual(feature_ssc([0, 1, 2])[0], 0)
        self.assertEqual(feature_ssc([0, 2, 1], threshold=1)[0], 0)

    def test_invalid_features(self):
        for fn in (feature_mdf, feature_mnf, feature_kurtosis, feature_vcf):
            with self.assertRaises(ValueError):
                fn(np.zeros(8))
        for call in (lambda: feature_vcf([0,1,2], -1),
                     lambda: feature_fr([0,1,2], 100, 1, 2),
                     lambda: feature_ssc([0,1,2], -1),
                     lambda: window_features([0,1,2], 4),
                     lambda: extract_features(np.empty((10,0)))):
            with self.assertRaises(ValueError):
                call()

    def test_labels(self):
        for labels in ([1,2]*10, [-1,1]*10, [0,np.nan]*10, np.zeros((10,2))):
            with self.assertRaises(ValueError):
                train_ann(np.ones((20,2)), labels, epochs=1)

    def test_group_holdout(self):
        g = np.repeat(np.arange(40), 2)
        y = g % 2
        x = np.arange(160.).reshape(80,2)**2
        r = train_ann(x, y, groups=g, epochs=1)
        parts = r["split_indices"]
        np.testing.assert_equal(np.sort(np.concatenate(list(parts.values()))), np.arange(80))
        self.assertEqual(sum(len(set(g[i])) for i in parts.values()), 40)
        fit = x[parts["train"]]
        np.testing.assert_allclose(r["scaler"].mean_, fit.mean(axis=0))
        np.testing.assert_allclose(r["scaler"].var_, fit.var(axis=0))
        self.assertEqual(r["scaler"].n_samples_seen_, len(fit))
        np.testing.assert_equal(r["y_test"], y[parts["test"]])
        self.assertEqual(r["confusion_matrix"].sum(), len(parts["test"]))

    def test_single_class_groups_fail_closed(self):
        g = np.repeat(np.arange(4), 10)
        with self.assertRaisesRegex(ValueError, "both labels"):
            train_ann(g[:, None], g % 2, groups=g, epochs=1)

    def test_no_duplicate_tail(self):
        from emg_foundation import segment
        self.assertEqual(len(segment(range(6), 4, 2, include_partial=True)), 2)


if __name__ == "__main__":
    unittest.main()
