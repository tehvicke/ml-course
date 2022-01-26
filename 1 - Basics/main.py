import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.io import loadmat
import numpy as np
import sys

%matplotlib notebook


# for part 1

# for part 2


def partOne(withExamples):
    # we create a vector from the array (1-d matrix)
    print('\n-------------------------\n          Part 1 - Numpy\n-------------------------')
    if withExamples:
        initArray = [7, 2, 9]
        vector_row = np.array(initArray)

        print("\n------ Creating a Vector ------")

        print(vector_row)
        print('The shape of this vector is:', vector_row.shape)

        # ---

        # matrix (2-d matrix)

        array1 = [1, 2, 3]
        array2 = [4, 5, 6]

        matrix = np.array([array1, array2])
        # matrix = np.array(array1, array2)

        print("\n\n------ Creating a Matrix ------")
        print(matrix)
        print("The shape is:", matrix.shape)

    print("\n\n------ Operations on arrays ------")
    """ TODO:
        Create two numpy array u and v of the same size
        """
    u = [1, 2, 3]
    v = [1, 2, 3]
    print("u =", u, ", v =", v)

    """ TODO:
        Uncomment the following line to see the result of adding the two arrays u and v
        """
    print("Appending:", u + v)  # this appends not adds

    resultAdd = np.add(u, v)
    print("Adding:", resultAdd)

    """ TODO:
        Substract the two arrays u - v and print the result
        """

    resultSub = np.subtract(u, v)
    # print(u - v) # doesn't work
    print("Substracting: ", resultSub)

    """ TODO:
        Multiply each element of the first array u with the corresponding element of the second
        array v, using u * v. Note that this is the elementwise multiplication and  NOT the dot
        product between the two vectors u and v.
        """
    # ...
    # resultMult = u * v # doesn't work
    resultMult = np.multiply(u, v)
    print("Multiplying:", resultMult)

    """ TODO:
        Multiply each element of the vector u by 2, using 2 * u
        """
    # ...
    resultMult2 = np.multiply(u, 2)
    print("Appending * 2:", u * 2)
    print("Multiplying by 2:", resultMult2)

    A = np.array([[1, 2, 3], [4, 5, 6]])
    B = np.multiply(A, 10)

    print("A =\n", A)
    print("B =\n", B)

    """ TODO:
        Complete the code to multiply each element of the matrix A by the corresponding
        element of matrix B. Note that this is not the matrix by matrix multiplication, it is a
        simple elementwise multiplication between the elements of the two matrices.
        """
    resultMatrixMult = np.multiply(A, B)
    print("Multiply:\n", resultMatrixMult)

    if withExamples:
        print("\n\n------ Datasets as numpy arrays ------")

        # This is a list of lists
        X = [[0, 2, 3],
             [1, 4, 5],
             [2, 6, 7],
             [3, 8, 9],
             [4, 2, 3],
             [5, 4, 5],
             [6, 6, 7],
             [7, 8, 9],
             [8, 2, 3]]

        # X is now a matrix (or a 2-dimensional numpy array)
        X = np.array(X)

        y = np.array([0, 1, 1, 0, 0, 0, 1, 1, 0])

        print("\n----- Input data X and outputs y :")
        print(X)
        print(y)

        print("\n----- Shape of X and y :")
        # 9 lines (data-points) and 3 columns (features)
        print("Shape of X: ", X.shape)
        print("Shape of y: ", y.shape)  # 9 output values

        print("\n----- Length of X and y (i.e. number of data-points) :")
        print(len(X))  # the number of data-points (n = 9). Same as X.shape[0]
        print(len(y))  # the length of the array y (n = 9).

        print("\n The number of features (i.e. columns in X) is", X.shape[1])

        print("\n\n------ Selecting subsets of arrays ------")

        print("The matrix X is:")
        print(X)
        print("Example 1. Subset of X between rows 2 to 6 (excluded) :")
        print(X[2:6])

        print("\nExample 2. Sub-array of y between index 2 to 6 (excluded) :")
        print(y[2:6])

        print("\nExample 3. Subset of X between rows 2 to 6, and columns 0 to 2 :")
        print(X[2:6, 0:2])

        print("\nExample 4. Subset of X between rows 2 to 6, and only column 1 :")
        print(X[2:6, 1])

        print("\nExample 5. Subset of X between rows 2 to 6, and only columns 0 and 2 :")
        print(X[2:6, [0, 2]])

        print("\nExample 6. An array from X consisting of all rows, and only column 0 :")
        print(X[:, 0])

        print("\nExample 7. An array from X consisting of all rows, and only the last column (-1) :")
        print(X[:, -1])

        print("\nExample 8. An array from X consisting of only row 2, and all columns :")
        print(X[2])  # same as X[2, :]

        print("\nExample 9. The scalar value from X at row 2 and column 0 :")
        print(X[2, 0])  # same as X[2][0]

        print("\nExample 10. Subset of X consisting of rows 2, 5 and 7  :")
        print(X[[2, 5, 7]])

    print("\n\n------ Dot product of two vectors ------")

    u = np.array([1, 2, 10])  # u has shape (3,)
    v = np.array([5, 1, 3])  # v has shape (3,)

    """ TODO:
    Compute here the dot product of u and v using three methods:
    - using the np.dot function
    - using the @ operator
    - using the euqation shown above (with the sum)
    You should get the same result with the three methods.
    """

    resultDot1 = np.dot(u, v)
    print("Dot product (np.dot):", resultDot1)

    resultDot2 = u @ v
    print("Dot product (u @ v):", resultDot2)

    resultDot3 = 0
    for x in range(3):
        resultDot3 += u[x]*v[x]

    resultDot3 = np.dot(u, v)
    print("Dot product (sum):", resultDot3)

    print("\n\n------ Product of a matrix and a vector ------")

    A = np.array([[1, 2, 3], [4, 5, 6]])
    v = np.array([6, 5, 2])

    """ TODO:
    Compute here the product of A and v. The product 
    should be a vector of dimension n=2.
    """

    resultProduct = A @ v
    print("Product matrix and vector:", resultProduct)

    print("\n\n------ Product of two matricies ------")

    # A has n=2 lines and d=3 columns
    A = np.array([
        [1, 2, 3],
        [4, 5, 6],
    ])

    # B has d=3 lines and k=4 columns
    B = np.array([
        [2, 8, 4, 9],
        [4, 1, 3, 2],
        [6, 5, 2, 5],
    ])

    """ TODO:
    Compute here the product of A and B. The product 
    should be a matrix of n=2 lines and k=4 columns.
    """

    resultMatrixMult = A @ B
    print("Dot product of two matrices:", resultMatrixMult)

    print("\n\n------ Make predictions with a linear machine learning model ------")

    # The parameters vectors corresponding to three linear models
    theta_model_1 = np.array([4, 3, 7, 2])  # parameters vector of model_1
    theta_model_2 = np.array([8, 2, -4, 8])  # parameters vector of model_2
    theta_model_3 = np.array([5, -1, 3, 6])  # parameters vector of model_3

    # Dataset represented as a matrix X
    X = np.array([[1, 5, 9, 2],
                  [1, 7, 3, 5],
                  [1, 5, 2, 8],
                  [1, 2, 1, 3],
                  [1, 3, 2, 1]])

    # New data-point x represented as a vector
    x = np.array([1, 3, 7, 4])

    """ TODO:
    Predict the output corresponding to the new data-point x using model_1 
    (i.e. using the parameters vector theta_model_1).
    The result should be a scalar value (just one output value)
    """

    output1 = x @ theta_model_1
    print("Prediction x with theta model 1:", output1)

    """ TODO:
    Predict the outputs corresponding to all data-points in the dataset X 
    using model_1 (i.e. using the parameters vector theta_model_1).
    The result should be a vector of len(X) outputs.
    """

    output2 = X @ theta_model_1
    print("Prediction X with theta model 1:", output2)

    """ TODO:
    Predict the outputs corresponding to all data-points in the dataset X 
    using model_1, model_2, and model_3.
    The result should be a matrix of len(X) lines and 3 columns (as we have 3 models)
    """

    thetaMatrix = np.array([theta_model_1, theta_model_2, theta_model_3])
    thetaMatrixTransposed = np.transpose(thetaMatrix)
    # output3 = @ thetaMatrix
    # print("X\n", X)
    # print("thetaMatrixTransposed\n", thetaMatrixTransposed)
    output3 = X @ thetaMatrixTransposed
    print("Prediction X with theta model 1,2 and 3:\n", output3)

    """ TODO:
    For each data-point, compute the average predicted output of the three models.
    Use the matrix of predicted outputs that you computed above. The result should 
    be a vector of len(X) outputs.
    For example: based on the figure shown above, the average predictions would be:
    [ (70 + 223 + 27) / 3,
    (25 + 212 + 4) / 3,
    ...,
    (31.7 + 214.7 + 14.8) / 3 ]
    """

    # we can do dot product of 1/3 to get the averages (same as looping over each vector and dividing by 3)
    predictionAverage = output3 @ [1/3, 1/3, 1/3]
    print("Prediction average:", predictionAverage)


def partTwo(withExamples):

    print('\n-------------------------\n          Part 2 - Matplotlib\n-------------------------')

    plt.show()

    mat = loadmat("datasets/simpleDataset.mat")
    X = mat["X"]

    if withExamples:
        print("X.shape:", X.shape)

    """ TODO:
    print a small subset of X (e.g. the 10 first rows) to see what it looks like.
    """

    print("X[0:10]:", X[0:10])

    # ...

    # fig, ax = plt.subplots()
    # ax.scatter(X[:, 0], X[:, 1])
    # fig.show()

    fig, ax = plt.subplots()  # creating a figure with one subplot

    """ TODO:
    Complete the code to produce a plot similar to the above picture
    """
    # Add a title to your figure:
    fig.suptitle("3 cluster dataset")

    # Add a text that describes the two dimensions of your scatter plot:
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")

    # Do a scattr plot with a personalized color and marker and legend:
    ax.scatter(X[:, 0], X[:, 1], color="blue",
               marker='o', label="Lot's of o's")
    ax.legend()

    fig.show()  # displaying our figure

# Main program


def main():
    args = sys.argv

    # withExamples = True
    withExamples = False
    if ('-e' in args):
        withExamples = True
    print('-------------------------\n          Lab 1\n-------------------------')

    if "-h" in args or len(args) == 1:
        print('Usage:\n  main.py [command]\n')
        print('Commands:')
        print('  -h\t\tShow help (this)')
        print('  -e\t\tAlso print examples')
        print('  -a\t\tRun all lab parts')
        print(
            '  1-4\t\tRun the lab parts selected. Can select multiple separated with space')
        print("\n")

    if '-a' in args or "1" in args:
        partOne(withExamples)
    if '-a' in args or "2" in args:
        partTwo(withExamples)


main()
