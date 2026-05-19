from typing import Optional

import pandas as pd
import numpy as np
import itertools
from scipy.optimize import least_squares
from sklearn.mixture import BayesianGaussianMixture
import enhanced_histogram as eh


def data_construction(df):
    cols_df = df.columns.tolist()
    df_new = pd.DataFrame(index=[], columns=cols_df)
    all_well = np.empty(0)

    for j in range(1, 13):
        df_s = df[df.MultiPointIndex == j]

        if len(df_s) == 0:
            continue

        wells = df_s.All_well_count.unique()[0]

        if wells > 5000:
            df_new = pd.concat([df_new, df_s])
            all_well = np.append(all_well, wells)

    all_well = np.sum(all_well)

    green = df_new.FITC_Sum - (df_new.FITC_Max + df_new.FITC_Min)
    red = df_new.mCherry_Sum - (df_new.mCherry_Max + df_new.mCherry_Min)

    return green, red, all_well, df_new


def green_init():
    lm1 = [3000, 5000, 7000]
    sigma1 = [500, 1000, 1500]
    sigma2 = [1000, 2000, 3000]

    combinations = itertools.product(lm1, sigma1, sigma2)

    df_init_g = pd.DataFrame(combinations, columns=["lm1", "sigma1", "sigma2"])
    df_init_g = df_init_g.sample(frac=1).reset_index(drop=True)

    return df_init_g


def red_init_2():
    lm1 = [35000, 40000, 45000, 50000]
    sigma1 = [2000, 3000, 4000]
    sigma2 = [3000, 4000, 5000]

    combinations = itertools.product(lm1, sigma1, sigma2)

    df_init_r2 = pd.DataFrame(combinations, columns=["lm1", "sigma1", "sigma2"])
    df_init_r2 = df_init_r2.sample(frac=1).reset_index(drop=True)

    return df_init_r2


def red_init_3():
    lm1 = [35000, 40000, 45000, 50000]
    lm2 = [55000, 60000, 65000, 70000]
    sigma1 = [2000, 3000, 4000]
    sigma2 = [3000, 4000, 5000]
    sigma3 = [3000, 4000, 5000]

    combinations = itertools.product(lm1, lm2, sigma1, sigma2, sigma3)

    df_init_r3 = pd.DataFrame(
        combinations, columns=["lm1", "lm2", "sigma1", "sigma2", "sigma3"]
    )
    df_init_r3 = df_init_r3.sample(frac=1).reset_index(drop=True)

    return df_init_r3


def set_init_1(v):
    x, y = eh.make(v)

    mu1_0 = x[np.argmax(y)]
    A1_0 = y[np.argmax(y)]

    return mu1_0, A1_0


def set_init_2(v, lm1) -> Optional[tuple[float, float, float, float]]:
    x, y = eh.make(v)

    x1 = x[(x < lm1)]
    y1 = y[(x < lm1)]
    x2 = x[(x > lm1)]
    y2 = y[(x > lm1)]

    if all(arr.size for arr in (x1, y1, x2, y2)):
        mu1_0 = x1[np.argmax(y1)]
        A1_0 = y1[np.argmax(y1)]
        mu2_0 = x2[np.argmax(y2)]
        A2_0 = y2[np.argmax(y2)]

    else:
        return None

    return mu1_0, A1_0, mu2_0, A2_0


def set_init_3(
    v, lm1, lm2
) -> Optional[tuple[float, float, float, float, float, float]]:
    x, y = eh.make(v)

    x1 = x[(x < lm1)]
    y1 = y[(x < lm1)]
    x2 = x[(x > lm1) & (x < lm2)]
    y2 = y[(x > lm1) & (x < lm2)]
    x3 = x[(x > lm2)]
    y3 = y[(x > lm2)]

    if all(arr.size for arr in (x1, y1, x2, y2, x3, y3)):
        mu1_0 = x1[np.argmax(y1)]
        A1_0 = y1[np.argmax(y1)]
        mu2_0 = x2[np.argmax(y2)]
        A2_0 = y2[np.argmax(y2)]
        mu3_0 = x3[np.argmax(y3)]
        A3_0 = y3[np.argmax(y3)]

    else:
        return None

    return mu1_0, A1_0, mu2_0, A2_0, mu3_0, A3_0


def gaussian(x, mu1, sigma1, A1):
    return A1 * np.exp(-((x - mu1) ** 2) / (2 * sigma1**2))


def double_gaussian(x, mu1, sigma1, A1, mu2, sigma2, A2):
    return A1 * np.exp(-((x - mu1) ** 2) / (2 * sigma1**2)) + A2 * np.exp(
        -((x - mu2) ** 2) / (2 * sigma2**2)
    )


def triple_gaussian(x, mu1, sigma1, A1, mu2, sigma2, A2, mu3, sigma3, A3):
    return (
        A1 * np.exp(-((x - mu1) ** 2) / (2 * sigma1**2))
        + A2 * np.exp(-((x - mu2) ** 2) / (2 * sigma2**2))
        + A3 * np.exp(-((x - mu3) ** 2) / (2 * sigma3**2))
    )


def gaussian_fitting(data, x, y):

    def residuals(params, x, y):
        model = gaussian(x, *params)
        return y - model

    mu1_0, A1_0 = set_init_1(data)
    sigma_0 = np.std(data)
    initial_guess = [mu1_0, sigma_0, A1_0]
    res = least_squares(residuals, initial_guess, args=(x, y))
    popt = res.x
    fitted_y = gaussian(x, *popt)
    SSR = np.sum(((y - fitted_y) ** 2) * x)
    SSR = np.sqrt(SSR)

    return popt, SSR, fitted_y


def double_gaussian_fitting(data, x, y, df_init):

    def residuals(params, x, y):
        model = double_gaussian(x, *params)
        return y - model

    params = []
    fitted_y = None
    error = 1e15

    for i in range(len(df_init)):
        initial_params = set_init_2(data, df_init.iloc[i, 0])
        if initial_params is None:
            pass
        else:
            mu1_0, A1_0, mu2_0, A2_0 = initial_params
            initial_guess = [
                mu1_0,
                df_init.iloc[i, 1],
                A1_0,
                mu2_0,
                df_init.iloc[i, 2],
                A2_0,
            ]
            res = least_squares(residuals, initial_guess, args=(x, y))
            popt = res.x
            fitted_y = double_gaussian(x, *popt)
            SSR = np.sum(((y - fitted_y) ** 2) * x)
            SSR = np.sqrt(SSR)

            if SSR < error:
                error = SSR
                params = popt

    return params, error, fitted_y


def triple_gaussian_fitting(data, x, y, df_init):

    def residuals(params, x, y):
        model = triple_gaussian(x, *params)
        return y - model

    params = []
    fitted_y = None
    error = 1e15

    for i in range(len(df_init)):
        initial_params = set_init_3(data, df_init.iloc[i, 0], df_init.iloc[i, 1])
        if initial_params is None:
            pass
        else:
            mu1_0, A1_0, mu2_0, A2_0, mu3_0, A3_0 = initial_params
            initial_guess = [
                mu1_0,
                df_init.iloc[i, 2],
                A1_0,
                mu2_0,
                df_init.iloc[i, 3],
                A2_0,
                mu3_0,
                df_init.iloc[i, 4],
                A3_0,
            ]
            res = least_squares(residuals, initial_guess, args=(x, y))
            popt = res.x
            fitted_y = triple_gaussian(x, *popt)
            SSR = np.sum(((y - fitted_y) ** 2) * x)
            SSR = np.sqrt(SSR)

            if SSR < error:
                error = SSR
                params = popt

    return params, error, fitted_y


def sort_params_2(params):

    mu_values = np.array([params[0], params[3]])
    sigma_values = np.array([params[1], params[4]])
    A_values = np.array([params[2], params[5]])

    sorted_indices = np.argsort(mu_values)

    mu_sorted = mu_values[sorted_indices]
    sigma_sorted = sigma_values[sorted_indices]
    A_sorted = A_values[sorted_indices]

    sorted_params = np.concatenate([mu_sorted, sigma_sorted, A_sorted])
    return sorted_params


def sort_params_3(params):

    mu_values = np.array([params[0], params[3], params[6]])
    sigma_values = np.array([params[1], params[4], params[7]])
    A_values = np.array([params[2], params[5], params[8]])

    sorted_indices = np.argsort(mu_values)

    mu_sorted = mu_values[sorted_indices]
    sigma_sorted = sigma_values[sorted_indices]
    A_sorted = A_values[sorted_indices]

    sorted_params = np.concatenate([mu_sorted, sigma_sorted, A_sorted])
    return sorted_params


def Mahalanobis_distance(mu1, mu2, sigma1, sigma2):
    Dm = (mu2 - mu1) / np.sqrt(sigma2**2 + sigma1**2)
    Dm = np.abs(Dm)
    return Dm


def FAP_R(data):
    x_0, y_0 = eh.make(data)

    x = x_0[x_0 < 10000]
    y = y_0[x_0 < 10000]

    X = np.repeat(x, y)

    n_components = 1
    vbgmm = BayesianGaussianMixture(n_components=n_components, random_state=42)
    vbgmm.fit(X.reshape(-1, 1))

    mu_r1 = vbgmm.means_[0, 0]
    sigma_r1 = np.sqrt(vbgmm.covariances_[0, 0, 0])
    civ = 3.29
    r1 = mu_r1 + civ * sigma_r1

    return mu_r1, sigma_r1, r1


def DPP4_G(data):
    x, y = eh.make(data)

    params, _, _ = double_gaussian_fitting(data, x, y, green_init())
    params = [abs(i) for i in params]
    params_sorted = sort_params_2(params)

    mu1 = params_sorted[0]
    mu2 = params_sorted[1]
    sigma1 = params_sorted[2]
    sigma2 = params_sorted[3]

    civ1 = 2.58
    civ2 = 3.29
    g2 = mu1 - civ1 * sigma1
    g3 = mu1 + civ2 * sigma1
    g4 = mu2 - civ2 * sigma2
    g5 = mu2 + civ2 * sigma2

    g_Dm = Mahalanobis_distance(mu1, mu2, sigma1, sigma2)

    return mu1, sigma1, mu2, sigma2, g2, g3, g4, g5, g_Dm


def DPP4_R(data, data_for_single, green, green_for_single, g2, g3, g4, g5):
    CIV1 = 2.58
    CIV2 = 3.29

    try:
        x, y = eh.make(data)

        params, _, _ = double_gaussian_fitting(data, x, y, red_init_2())
        params = [abs(i) for i in params]
        params_sorted = sort_params_2(params)

        mu1 = params_sorted[0]
        mu2 = params_sorted[1]
        sigma1 = params_sorted[2]
        sigma2 = params_sorted[3]

        r_Dm_2 = Mahalanobis_distance(mu1, mu2, sigma1, sigma2)
        r_Dm_3 = None
        number_of_red_peaks = 2

        if r_Dm_2 < 1:
            params, _, _ = triple_gaussian_fitting(data, x, y, red_init_3())
            params = [abs(i) for i in params]
            params_sorted = sort_params_3(params)

            mu1 = params_sorted[0]
            mu2 = params_sorted[1]
            sigma1 = params_sorted[3]
            sigma2 = params_sorted[4]

            r2 = mu1 - CIV2 * sigma1
            r3 = mu1 + 15000
            r4 = mu2 - CIV1 * sigma2
            r5 = mu2 + CIV2 * sigma2

            r_Dm_3 = Mahalanobis_distance(mu1, mu2, sigma1, sigma2)
            number_of_red_peaks = 3

            if r_Dm_3 < 0.2:
                data_1 = data_for_single[
                    (g2 < green_for_single) & (green_for_single < g3)
                ]
                x1, y1 = eh.make(data_1)
                params_1, _, _ = gaussian_fitting(data_1, x1, y1)

                params_1 = [abs(i) for i in params_1]
                mu1, sigma1, _ = params_1
                r5 = mu1 + CIV1 * sigma1

                data_2 = data_for_single[
                    (g4 < green_for_single) & (green_for_single < g5)
                ]
                x2, y2 = eh.make(data_2)
                params_2, err_g2, _ = gaussian_fitting(data_2, x2, y2)
                params_2 = [abs(i) for i in params_2]
                mu2, sigma2, _ = params_2

                r3 = mu2 + CIV1 * sigma2

                r2 = r4 = 0
                number_of_red_peaks = 1

        else:
            r2 = mu1 - CIV2 * sigma1
            r3 = mu1 + 15000
            r4 = mu2 - CIV1 * sigma2
            r5 = mu2 + CIV2 * sigma2

        return (
            mu1,
            sigma1,
            mu2,
            sigma2,
            r2,
            r3,
            r4,
            r5,
            r_Dm_2,
            r_Dm_3,
            number_of_red_peaks,
        )

    except Exception:
        data_1 = data_for_single[(g2 < green_for_single) & (green_for_single < g3)]
        x1, y1 = eh.make(data_1)
        params_1, _, _ = gaussian_fitting(data_1, x1, y1)
        params_1 = [abs(i) for i in params_1]
        mu1, sigma1, _ = params_1
        r5 = mu1 + CIV1 * sigma1

        data_2 = data_for_single[(g4 < green_for_single) & (green_for_single < g5)]
        x2, y2 = eh.make(data_2)
        params_2, _, _ = gaussian_fitting(data_2, x2, y2)
        params_2 = [abs(i) for i in params_2]
        mu2, sigma2, _ = params_2
        r3 = mu2 + CIV1 * sigma2

        r2 = r4 = 0
        number_of_red_peaks = 1
        r_Dm_2 = r_Dm_3 = None

        return (
            mu1,
            sigma1,
            mu2,
            sigma2,
            r2,
            r3,
            r4,
            r5,
            r_Dm_2,
            r_Dm_3,
            number_of_red_peaks,
        )
