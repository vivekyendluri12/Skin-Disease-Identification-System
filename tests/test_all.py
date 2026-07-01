"""
Unit tests — run: pytest tests/test_all.py -v
"""
import sys, os, numpy as np, torch, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

class TestClassifier:
    @pytest.mark.parametrize("name", ["mobilenetv2","efficientnetb0"])
    def test_output_shape(self, name):
        from modules.classification.models import SkinClassifier
        m = SkinClassifier(name, pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        assert m(x).shape == (2, 6)

    def test_focal_loss(self):
        from modules.classification.models import FocalLoss
        l = FocalLoss(gamma=2)
        assert not torch.isnan(l(torch.randn(8,6), torch.randint(0,6,(8,))))

    def test_freeze_unfreeze(self):
        from modules.classification.models import SkinClassifier
        m = SkinClassifier("mobilenetv2", pretrained=False)
        m.freeze_backbone()
        assert all(not p.requires_grad for p in m.backbone.parameters())
        m.unfreeze_top(10)

class TestMorphology:
    def test_circle_mask(self):
        import cv2
        from modules.features.morphology import extract
        mask = np.zeros((128,128), np.uint8)
        cv2.circle(mask,(64,64),30,1,-1)
        f = extract(mask)
        assert f.area_ratio > 0
        assert 1.0 <= f.border_irregularity

    def test_empty_mask(self):
        from modules.features.morphology import extract
        f = extract(np.zeros((128,128), np.uint8))
        assert f.area_ratio == 0

    def test_vector_shape(self):
        import cv2
        from modules.features.morphology import extract
        mask = np.zeros((128,128), np.uint8)
        cv2.circle(mask,(64,64),30,1,-1)
        assert extract(mask).to_vector().shape == (6,)

class TestMCDropout:
    def test_shapes(self):
        from modules.classification.models  import SkinClassifier
        from modules.uncertainty.mc_dropout  import MCDropout
        m  = SkinClassifier("mobilenetv2", pretrained=False)
        mc = MCDropout(m, torch.device("cpu"), T=3)
        x  = torch.randn(2,3,224,224)
        me, va = mc.predict(x)
        assert me.shape == (2,6)
        assert (va >= 0).all()

    def test_temperature_scaling(self):
        from modules.uncertainty.mc_dropout import TemperatureScaling
        ts = TemperatureScaling()
        l  = torch.randn(50,6); lb = torch.randint(0,6,(50,))
        T  = ts.fit(l, lb)
        assert T > 0
        p  = ts.calibrate(l)
        assert np.allclose(p.sum(1), 1, atol=1e-5)

class TestXAI:
    def test_heatmap_iou(self):
        from modules.explainability.xai import heatmap_iou
        m = np.zeros((64,64)); m[16:48,16:48]=1
        assert heatmap_iou(m, m.astype(np.uint8)) > 0.9

    def test_pointing_game(self):
        from modules.explainability.xai import pointing_game
        h = np.zeros((64,64)); h[32,32]=1
        g = np.zeros((64,64),np.uint8); g[28:36,28:36]=1
        assert pointing_game(h, g) == True

class TestReferral:
    def test_mlp_range(self):
        from modules.referral.referral import ReferralMLP
        m = ReferralMLP()
        x = torch.randn(4, 14)
        o = m(x)
        assert o.shape == (4,)
        assert (o>=0).all() and (o<=1).all()

    def test_decision_tiers(self):
        from modules.referral.referral import risk_to_decision
        assert risk_to_decision(0.10).urgency == "Low Risk"
        assert risk_to_decision(0.45).urgency == "Moderate Risk"
        assert risk_to_decision(0.70).urgency == "High Risk"
        assert "Critical" in risk_to_decision(0.95).urgency

    def test_feature_shape(self):
        from modules.referral.referral import build_features
        p = np.random.dirichlet([1]*6, 5).astype(np.float32)
        m = np.random.rand(5,6).astype(np.float32)
        v = np.random.rand(5,6).astype(np.float32)
        c = p.argmax(1)
        assert build_features(p,m,v,c).shape == (5, 14)

class TestFairness:
    def test_group_metrics(self):
        from modules.fairness.fairness import compute_group_metrics
        rng = np.random.default_rng(0)
        y_t = rng.integers(0,6,200); y_p = y_t.copy()
        y_p[:20] = rng.integers(0,6,20)
        g   = rng.choice(["A","B","C"],200)
        r   = compute_group_metrics(y_t,y_p,g)
        assert "disparities" in r
        assert r["disparities"]["f1_disparity"] >= 0

class TestMetrics:
    def test_compute_metrics(self):
        from utils.metrics import compute_metrics
        y_t = np.array([0,1,2,3,4,5]*5)
        y_p = y_t.copy(); y_p[0]=1
        m = compute_metrics(y_t,y_p)
        assert "accuracy" in m and "macro_f1" in m

    def test_ece(self):
        from utils.metrics import compute_ece
        y_t  = np.random.randint(0,6,100)
        y_pr = np.random.dirichlet([1]*6, 100)
        cal  = compute_ece(y_t, y_pr)
        assert 0 <= cal["ece"] <= 1
        assert cal["brier"] >= 0

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
