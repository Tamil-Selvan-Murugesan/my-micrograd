from my_micrograd.nn import MLP


def train(NN, Xs, Ys, epochs=20, lr=0.05):
    for i in range(epochs):
        # forward pass and calculate the loss
        preds = [NN(x) for x in Xs]
        loss = sum((Yact - Ypred)**2 for Yact, Ypred in zip(Ys, preds))

        # reset the grads to zero, then backward pass
        NN.zero_grad()
        loss.backward()

        # update the params
        for p in NN.parameters():
            p.data -= lr * p.grad

        print(i, loss.data)


if __name__ == "__main__":
    NN = MLP(3, [5, 5, 1])

    Xs = [
        [2.0, 3.0, -1.0],
        [3.0, -1.0, 0.5],
        [0.5, 1.0, 1.0],
        [1.0, 1.0, -2.0],
        [-2.0, -1.0, 3.0],
    ]

    Ys = [1.0, -1.0, -1.0, 1.0, -1.0]

    train(NN=NN, Xs=Xs, Ys=Ys)
