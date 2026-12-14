Light curves with Gaussian uncertainties
****************************************

Suppose a data reduction pipeline gives you a background-subtracted count
rate and a Gaussian uncertainty for each time bin. Pass the one-sigma
uncertainties to :class:`~stingray.Lightcurve` as ``err`` and set
``err_dist="gauss"``. Stingray cannot infer these uncertainties from the
net count rate. If you omit ``err`` with ``err_dist="gauss"``, the error
arrays contain zeros.

Count rates and counts
======================

Use ``input_counts=False`` when both the rates and their uncertainties
are in counts per second. Here the bin centres are in seconds and each
bin is two seconds wide.

>>> from stingray import Lightcurve
>>> time = [1., 3., 5.]
>>> rate = [4., 6., 8.]
>>> rate_err = [0.5, 1., 0.5]
>>> lc = Lightcurve(time, rate, dt=2., input_counts=False,
...                 err=rate_err, err_dist="gauss")
>>> lc.countrate_err.tolist()
[0.5, 1.0, 0.5]

Stingray multiplies both the rate and its uncertainty by the bin width
to convert them to counts.

>>> lc.counts.tolist()
[8.0, 12.0, 16.0]
>>> lc.counts_err.tolist()
[1.0, 2.0, 1.0]

If your data are already in counts per bin, use ``input_counts=True``
(the default) and supply ``err`` in counts per bin as well.

Estimating excess variance
==========================

The warning when you create ``lc`` is a reminder that some methods assume
Poisson statistics. For example, :meth:`~stingray.Lightcurve.bexvar` models
the observed photon counts and does not use your Gaussian error bars.

To estimate how much of the observed variance remains after accounting for
measurement errors, :func:`~stingray.utils.excess_variance` subtracts the
mean of the squared count errors from the sample variance of the counts.
Here the sample variance is 16 and the mean squared error is
:math:`(1^2 + 2^2 + 1^2)/3 = 2`, giving an excess variance of 14 in
squared counts.

>>> from stingray.utils import excess_variance
>>> variance, variance_err = excess_variance(lc, normalization="none")
>>> float(variance)
14.0
