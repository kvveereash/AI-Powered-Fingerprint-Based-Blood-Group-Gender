import numpy as np
from sklearn.cluster import MiniBatchKMeans

class BoWEncoder:
    def __init__(self, n_clusters=200):
        self.kmeans = MiniBatchKMeans(n_clusters=n_clusters)

    def fit(self, descriptors):
        self.kmeans.fit(descriptors)

    def transform(self, descriptors):
        histogram = np.zeros(self.kmeans.n_clusters)
        words = self.kmeans.predict(descriptors)
        for w in words:
            histogram[w] += 1
        return histogram
