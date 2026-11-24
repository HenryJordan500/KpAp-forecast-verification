# Human Discussion of Key Decisions and Results for Project

## Data Preprocessing

### Forecast CSV File Structure

Each forecast is stored in a wide csv file. The columnn is "Forecast Issued" which is the day and time the forecast was generated. The second column is "Forecast Start" which is the time at the begining of the window of the first forecasted Kp value. The third column is "Start Offset (hr)" which is the number of hours between the issue time and start time. Then the remaining columns indicate the the duration from the forecast start to the end of the forecasted 3-hour Kp window 

### SWPC Forecast Issue Time

The SWPC Kp forecasts from the geomag_forecast and three_day_forecast reports include an issue time. The more extensive Kp forecast from the internal SWPC spreadsheet only provides a day that it was issued. It is a neccessary step in the analysis to determine a time at which it was issued in order to compare it to the correct baseline forecast. 

We compared the forecasts within the SWPC sheet to those in the geomag_forecast and three_day_forecast reports. We found that both the three_day_forecast and geomag_forecast matched very well (over 95% of slots match). The geomag_forecast report was more often what was represented on the first day (96% vs. 88%) while both forecasts were provided by the sheet 99% of the time on the 2nd and 3rd day. 

Given that the issue time of the three_day_forecast is provided around 3 hours after the geomag_forecast, it would appear that the sheet is generated around the time of the geomag_forecast. Then, as new information becomes available, a human forecaster slightly tweaks some of these values as new information comes in between the releases of geomag_forecast and three_day_forecast. As there is not a 100% match between any of the forecasts it is unclear exactly when the sheet is generated and how it is modified between each forecast is released. However, I think we can anchor it to the geomag_forecast and say that it is likely generated slightly before the report is released and then modified as new information is available to generate the reports. 

The decision is that the forecast will be declared issued at 21:00UTC on the day indicated in the SWPC sheet


## Forecast Verfication

### Handling Limited Lead Times

As SWPC only released one forecast per day there is a limited number of lead times for each storm event (we amy be able to use both geomag, sheet, and three_day to slightly expand the number of lead times but I don't feel like this is robust). For example, if a storm arrives at 12:00UTC we will only have a 12hr, 36hr, and 60hr lead time for that event. So doing any analysis of forecasts as a function of 3 hour lead time will not produce a large enough sample size to be significant. So we will group all lead times in 24 hour buckets, 0-24hr, 24-48hr, 48-72hr. This additionally protects against errors dependent on UTC issue time slot as all slots are counted togeather

### Resampling to Account for Time Series Correlation

The uncertainty on forecast verification metrics is often underestimated due to the time series correlation of the data. For example, Kp is strongly correlatedin time during solar storms. Standard bootstrap methods, which resample data randomly with replacement are inadequate as they destory autocorrelation. In this case we want to use a circular block (CB) bootstrap method. This selects time series blocks of length $l$ and resamples the blocks rather than individual data points. Then, resample and join blocks until the new series is as long as the original. One value is computed for the new series rather than individual data points and preserves time series statistics. The block length $l$ is chosen prior to analysis start and resample number $B$ is a hyperparameter tuned during the analysis process. One wants a block length large enough the capture time correlation but small enough to maintain diversity of the sample. Thus it is chosen based on when error decorrelates in the data. Resample number is tuned by increasing the resample number until results do not significantly differ as $B$ increases. Blocks are defined as $l$ consecutive issue days. Do not resample the 3-hour slots directly as this breaks apart the overlap between consecutive issues. Compare forecasts within the same resampled block. For example, compute statistics for SWPC, persistence, and recurrence all within the same resample and repeat for $B$ blocks. Handle subsets inside of the resample. For example, construct an entire resampled dataset and compute statistics for storm/quiet time within each resample. 

### Basic Error Analysis

Basic quantitivative measures of forecast skill such as RMSE, MSE etc... Performance of forecasts during quiet time, storm time, seasonally etc..

Compute RMSE, MAE, ME, PE

### Binary Storm Prediction

Measure forecast skill in predicting storm occurance. If given storm threshold Kp was exceeded within a given tolerance window from the SWPC forecast. We provide a breakdown of this skill under various conditions. G1 (Kp >= 5), G2 (Kp >= 6), G3 (Kp >= 7). Seasonal breakdown

Compute HSS, POD, POFD, FAR, FB, ROC curve

### Storm Onset Prediction

Quantify the forecasts skill in determining the storm onset time.

### Storm Duration Prediction

Quantify forecasts skill in predicting storm duration.