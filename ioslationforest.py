import numpy as np
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
#generating random points 
np.random.seed(42)
X_normal=0.5*np.random.rand(100,2)
X_outliners=np.random.uniform(low=-4,high=4,size=(10,2))
X=np.vstack([X_normal,X_outliners])
cf=IsolationForest(contamination='auto',random_state=42)
cf.fit(X)
a=cf.predict(X)
print(a)
plt.figure(figure_size=(8,6))

