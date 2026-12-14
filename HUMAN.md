# Human Discussion of Key Decisions and Results for Project

## Data Preprocessing

### Forecast CSV File Structure

Each forecast is stored in a wide csv file. The columnn is "Forecast Issued" which is the day and time the forecast was generated. The second column is "Forecast Start" which is the time at the begining of the window of the first forecasted Kp value. The third column is "Start Offset (hr)" which is the number of hours between the issue time and start time. Then the remaining columns indicate the the duration from the forecast start to the end of the forecasted 3-hour Kp window 

### SWPC Forecast Issue Time

The SWPC Kp forecasts from the geomag_forecast and three_day_forecast reports include an issue time. The more extensive Kp forecast from the internal SWPC spreadsheet only provides a day that it was issued. It is a neccessary step in the analysis to determine a time at which it was issued in order to compare it to the correct baseline forecast. 

We compared the forecasts within the SWPC sheet to those in the geomag_forecast and three_day_forecast reports. We found that both the three_day_forecast and geomag_forecast matched very well (over 95% of slots match). The geomag_forecast report was more often what was represented on the first day (96% vs. 88%) while both forecasts were provided by the sheet 99% of the time on the 2nd and 3rd day. 

Given that the issue time of the three_day_forecast is provided around 3 hours after the geomag_forecast, it would appear that the sheet is generated around the time of the geomag_forecast. Then, as new information becomes available, a human forecaster slightly tweaks some of these values as new information comes in between the releases of geomag_forecast and three_day_forecast. As there is not a 100% match between any of the forecasts it is unclear exactly when the sheet is generated and how it is modified between each forecast is released. However, I think we can anchor it to the geomag_forecast and say that it is likely generated slightly before the report is released and then modified as new information is available to generate the reports. 

The decision is that the forecast will be declared issued at 21:00UTC on the day indicated in the SWPC sheet

### Storm Time Classification

For binary storm prediction metrics a simple threshold is used to designate storm times. For example, G1 storm times are classified as times when real Kp is greater than 5, G2 storms real Kp greater than 6 etc... Note that SWPC created this scale during the era of 5-, 5o, 5+ Kp scale which corresponds to 4.67, 5.0, 5.33 on the modern scale. This is done on a per 3-hour slot basis.

When computing non-classification metrics such as RMSE we are unable to divide the interval based on extreme events as this violates statistical properties required for our analysis. There may be some way to do this later but for now we will not do it. 



## Forecast Verfication

### Handling Limited Lead Times

As SWPC only released one forecast per day there is a limited number of lead times for each storm event (we amy be able to use both geomag, sheet, and three_day to slightly expand the number of lead times but I don't feel like this is robust). For example, if a storm arrives at 12:00UTC we will only have a 12hr, 36hr, and 60hr lead time for that event. So doing any analysis of forecasts as a function of 3 hour lead time will not produce a large enough sample size to be significant. So we will group all lead times in 24 hour buckets, 0-24hr, 24-48hr, 48-72hr. This additionally protects against errors dependent on UTC issue time slot as all slots are counted togeather

### Resampling to Account for Time Series Correlation

The uncertainty on forecast verification metrics is often underestimated due to the time series correlation of the data. For example, Kp is strongly correlated in time during solar storms. Standard bootstrap methods, which resample data randomly with replacement are inadequate as they destory autocorrelation. In this case we want to use a circular block (CB) bootstrap method. This selects time series blocks of length $l$ and resamples the blocks rather than individual data points. Then, resample and join blocks until the new series is as long as the original. One value is computed for the new series rather than individual data points and preserves time series statistics. The block length $l$ is chosen prior to analysis start and resample number $B$ is a hyperparameter tuned during the analysis process. One wants a block length large enough the capture time correlation but small enough to maintain diversity of the sample. Thus it is ideally chosen when error decorrelates in the data. This does not always occur and other arguments involving physical reasoning or statiscal block size selection tecniques must be used. Resample number is tuned by increasing the resample number until confidence intervals become stable. Blocks are defined as $l$ consecutive issue days. Do not resample the 3-hour slots directly as this breaks apart the overlap between consecutive issues. Compare forecasts within the same resampled block. For example, compute statistics for SWPC, persistence, and recurrence all within the same resample and repeat for $B$ resamples. Handle subsets inside of the resample.

#### Block Size Selection

When picking block size we want a block size large enough that it captures the time correlation while being short enough to maintain variability in the dataset. There are several physical sources of time corrleation in our dataset. The shortest is geomagnetic storms which have time scales of 1-3 days. Then the 27-day rotation period of the Sun provides an intermediate time scale. Next, There is a seasonal variability due to more efficient magnetic reconneciton during the equinoxes from the Russell-McPherron effect. Finally, solar cycle variability provides a very long time scale, which is not captured within our dataset, as only around 1.25 full solar cycles are present. There are several automatic methods of block size determination but due to the extremly long range solar cycle variation they fail to provide a meaningful estimate. Thus we must make a choice of $l$ based on several indicators. The first is the autocorrelation function of our time series error (SWPC and baseline forecasts error and loss-difference). We want to pick a block length that captures large chuncks of correlation. In the ACF plots we can see a large decrease in correlation over 3 days. For series correlated with reccurrance, there were additional bumps at 27 days and 54 days. For several series, ACF never converges to zero, even over long times, which indicates a slow variation in the mean. We also examine the bootstrap standard error as a function of block size. Our plots are normalized by the bootstrap standard error of the single block size, which is identical to an iid bootstrap, to examine how the BSE converges as a function of block size. The BSE estimates the standard deviation of a given statistic through the bootstrap process. It directly impacts the size of the confidence interval width with a larger BSE leading to a larger confidence interval. So if you pick a block size with a smaller BSE you are underestimating the confidence interval. The exception  is for some statistics whose SE falls as I grows. Additionally,for large $l$, the uncertainty in the bootstraps SE estimate is no longer insignificant. This occurs around 60 days when BSE uncertainity is around $\pm$ 6%. BSE depends on block size due to the time correlation of the data. We would ideally pick the smallest block size for which all statistics converge to a non-increasing BSE. However, for our statistics a variety do not converge for large $l$. This is due to the large scale solar cycle variability. Thus we must pick a block length that is appropriate for most statistics and qualify our confidence intervals for the statistics where variability is not captured. The majority of statistics BSE leveled off in 5-10 days. Unfortunately several key statistics such as RMSE and MAE never level off. 

We chose $l = 90$ for our analysis for several reasons. We fix this for all statistics as it puts every statistic in the same resamples and maintains a joint distribution which allows for joint statements to be made about the statistics. First, it captures most of our non-solar cycle physical arguments for variability. Second, the SE scan demonstrates that this captures more of the variability in the statistics which do not converge while not causing decay in most of the statistics which has already converged. It also limits the decay in the few statistics which had begun to decay for larger block sizes. As the CIs do not capture variability due to solar cycle they only make claims about the solar conditions present in the date range of the study. They say nothing about other solar cycles. We record the SE at $l = 5$ and $l = 180$ to enable sensitivity analysis of the confidence intervals of each individual statistic.


#### Choosing Resample Number $B$

We want to pick $B$ such that the 95% confidence interval are stable. We measure this by simulating many resamples and determining when the reruns have a small error. This is not that importabt as each resample is very quick to compute so we can run a very large number well beyond what is needed for convergence. Thus we pick $B = 50000$ 

### Basic Error Analysis

Basic quantitivative measures of forecast skill such as RMSE, MSE etc... 

Compute RMSE, MAE, ME, PE

### Binary Storm Prediction

Measure forecast skill in predicting storm occurance. If given storm threshold Kp was exceeded within a given tolerance window from the SWPC forecast. We provide a breakdown of this skill under various conditions. G1 (Kp >= 4.67), G2 (Kp >= 5.67), G3 (Kp >= 6.67). Included changeable tolerance window so that a valid prediction will still be counted if it is within X hours on either side of forecast prediction. 

Compute HSS, TSS, POD, POFD, FAR, bias, FB, ROC curve

### Storm Onset Prediction

Quantify the forecasts skill in determining the storm onset time. We will do this later

### Storm Duration Prediction

Quantify forecasts skill in predicting storm duration. We will figure out a way to do this later