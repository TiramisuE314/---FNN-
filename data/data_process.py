from sklearn.datasets import make_classification

X, y = make_classification(
    n_samples=5000,       # 样本数量
    n_features=4,         # 特征数量
    n_classes=2,          # 类别数量
    n_clusters_per_class=1,
    random_state=42
)

with open('data.csv', 'w') as f:
    f.write('feature1,feature2,label\n')
    for i in range(len(X)):
        f.write(f"{X[i][0]},{X[i][1]},{y[i]}\n")
