from sklearn.datasets import make_moons

X, y = make_moons(
    n_samples=5000,
    noise=0.15,
    random_state=42
)

with open('moon_data.csv', 'w') as f:
    f.write('feature1,feature2,label\n')
    for i in range(len(X)):
        f.write(f"{X[i][0]},{X[i][1]},{y[i]}\n")