"""Tests rapides du découpage, de la causalité et du calcul des métriques."""
import unittest
import torch, numpy as np
from modele import Detecteur,describe,indices,scores
from experience import bilan,choisir,persistance

class Tests(unittest.TestCase):
    def test_indices(self):
        t=np.arange(-2400,2401,60)
        a,b=indices(t)
        self.assertFalse(set(a)&set(b))
        self.assertTrue(max(t[a])<0)
        self.assertEqual(t[b[6]],0)
    def test_confirmation(self):
        p=np.array([[.9,.1,.9],[.1,.8,.8]])
        np.testing.assert_array_equal(persistance(p).max(1)>=.7,[False,True])
        t=np.tile(np.arange(-6,3)*60,(2,1))
        d=bilan(np.array([0,1]),p,t,.7)
        self.assertEqual(d['mediane_s'],120)
        self.assertEqual(d['VP'],1)
        self.assertEqual(d['FP'],0)
    def test_futur(self):
        z=torch.randn(20,1280,5,9)
        m=Detecteur().eval()
        with torch.no_grad():
            a=scores(m,describe(z)[None])
            z[11:]+=3
            b=scores(m,describe(z)[None])
        self.assertTrue(torch.allclose(a[:,:5],b[:,:5]))
        self.assertEqual(a.shape,(1,14))
    def test_choix(self):
        v=[dict(seuil=.3,FP=3,FN=0,f1=.8),dict(seuil=.7,FP=0,FN=2,f1=.9)]
        self.assertEqual(choisir(v),dict(prudent=.7,equilibre=.7,sensible=.3))
    def test_cache(self):
        from pathlib import Path
        if not Path('donnees.npz').exists():self.skipTest("Cache absent")
        with np.load('donnees.npz') as a:
            for g in set(a['group']):
                mask=a['group']==g
                self.assertEqual(len(set(a['split'][mask])),1)
                self.assertEqual(sorted(a['y'][mask]),[0,1])
            self.assertTrue(np.isfinite(a['x']).all())

if __name__=='__main__':unittest.main()
