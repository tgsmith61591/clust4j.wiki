Pre-processing your input data
==============================

As with all families of machine learning algorithms, performance is a function of the quality of the input data.  Clust4j includes the following `Transformer` classes:

  - `BoxCoxTransformer`
  - `MeanCenterer`
  - `MedianCenterer`
  - `MinMaxScaler`
  - `PCA`
  - `RobustScaler`
  - `StandardScaler`
  - `WeightTransformer`
  - `YeoJohnsonTransformer`

As with many other clust4j classes, their interface is written to be familiar to sklearn users. All `Transformer` classes can be used in the following pseudo-code method:

```java
RealMatrix X1 = some_data;
RealMatrix X2 = some_other_data;

// initialize and fit
Transformer t = new StandardScaler().fit(X1);

// transform train and test
RealMatrix train = t.transform(X1);
RealMatrix test  = t.transform(X2);

// you can also inverse transform
RealMatrix inverse_train = t.inverseTransform(train); // should equal X1
```


### Pre-processing in practice (in conjunction with the `Pipeline` object)

Clust4j includes a toy `DataSet` of intertwining crescents for bench-marking various algorithms (see `ExampleDataSets.loadToyMoons()`). Most algorithms cannot segment the two classes without any pre-processing:

