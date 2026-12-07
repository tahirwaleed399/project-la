To start, run: .venv\Scripts\python.exe main.py (the environment is already set up here).

All the code is in main.py: settings at the top, then the functions,
and the experiment itself at the bottom.

Change image_name, noise_levels, seed, ranks, or show_plot near the top of main.py.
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

The table, image comparison, and PSNR-versus-rank plot are saved in results/.
Running again replaces the results for that image.
MSE measures the difference from the original image; lower is better.
PSNR = 10 * log10(255^2 / MSE) in dB; higher is better.
A smaller rank can reduce noise, but can also remove real image details.

On another computer, set up once:
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py
