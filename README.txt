Double-click run.cmd to start. The Python environment is already set up here.

Read the code in this order:
1. main.py        Settings and the five steps of the experiment.
2. image_tools.py Loading an image, adding noise, and calculating MSE.
3. svd.py         Our SVD function and rank-k image reconstruction.
4. output_tools.py Saving the text report and image comparison.

Change image_name, noise_level, seed, ranks, or show_plot near the top of main.py.
Choose an image from images/. Each image is resized to 256 x 256 grayscale.
Full rank (256) is automatically added to the ranks you choose.

The SVD uses np.linalg.eigh to find eigenvalues and eigenvectors.
Our code builds U, the singular values, and V transpose from these vectors.
It does not call np.linalg.svd. The SVD function supports square images.
The Gram-Schmidt helper is only needed when a singular value is zero.

Useful NumPy notation:
matrix.T       Transpose: swap rows and columns.
matrix.shape   The number of rows and columns.
matrix[:, i]   Every row of column i.
matrix[:k, :]  The first k rows.
matrix[:, :k]  The first k columns.
np.dot(A, B)   Matrix multiplication (or a dot product for vectors).

The report and comparison plot are saved in results/.
Running again replaces the results for that image.
MSE measures the difference from the original image; lower is better.
A smaller rank can reduce noise, but can also remove real image details.

On another computer, set up once:
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py
