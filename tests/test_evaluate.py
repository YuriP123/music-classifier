import numpy as np

from src.evaluate import precisionAtK

def test_precision_at_k_partial():
    # toy dataset first
    XqueryRef = np.array([[1.0,0.1], [1.0,0.3], [0.1,1.0], [0.3,1.0], [1.0,0.2]])
    YqueryRef = np.array([0,0,1,1,1])
    Xquery = np.array([[1.0,0.0],[0.0, 1.0]])
    Yquery = np.array([0,1])
    k = 2
    expected = np.array([0.5,1.0])
    
    result = precisionAtK(Xquery,Yquery,XqueryRef,YqueryRef,k)

    np.testing.assert_allclose(result,expected)


def test_precision_at_k_uses_cosine_not_dot_product():
    # Scale testing
    XqueryRef = np.array([[10, 10], [0, 1]],)
    YqueryRef = np.array(["A","B"])
    Xquery = np.array([[0,1]])
    Yquery = np.array(["B"])
    k=1
    expected = np.array([1.0])
    
    result = precisionAtK(Xquery,Yquery,XqueryRef,YqueryRef,k)

    np.testing.assert_allclose(result,expected)

