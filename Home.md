### Development plan:

I want to modify development plan a little bit:

**14.05-20.05** Core functions: VW object, model parameters control, setup and load() (example parser)

**21.05-27.05** Core functions: load() (example parser), test() and train()

**28.05-03.06** Core functions: model inspection, debugging and printing

**04.06-10.06** Core functions: NN and advanced models and Phase 1 evaluation

**18.06-24.06** Core functions: NN and advanced models and Phase 1 evaluation and tests

**25.06-01.07** Data import functions

**02.07-08.07** Data import functions and tests

**09.07-15.07** Generic functions

**16.07-22.07** Generic functions

**23.07-29.07** Generic functions, bug fixes and tests

**30.07-05.08** Documentation and examples

**06.08-14.08** Final evaluation


***


#### **14.05-20.05** This week I will start with core functions:
```
// Create model object and pass parameters
vw_mdl <- vw.setup()

// Load data into the model
vw.load()
```


##### 1) Split parameters control.

VW has many different parameters and it's easy to get lost in them. I want to find a flexible solution for parameters handling so that it will be easy to just train a simple model but also possible to set up a complex analysis.

I propose to create a setup function:

```
vw_mdl <- vw.setup(mode = "binary", loss = "logistic", num.passes = 10, ...)
```

This function will create `vw_mdl` object of a new class `vw`. 
It can be used to set up simple models using only general parameters.

The most important parameter is `mode=`.
It will define which learning algorithm from `libvw` is used.
```
mode = c("binary",
         "multiclass",
         "lda",
         "nn",
         "factorization",
         "search",
         "ksvm",
         "cb",
         "bootstrap")
```

Depending on which `mode` is selected different models will be created with different parameters avaliable.

`vw_mdl` object will have model parameters List with all possible parameters there.
Users can modify individual parameters using a function:
```
// Set value for some parameter.
vw.arg(vw_model, "l1") <- TRUE
// Print model parameters in a human-readable format
print(vw.args(vw_model))
// Set a List of parameters
vw.args(vw_model) <- list(l1 = TRUE, num.passes = 10)
```

##### 2) Start rewriting standard parser.

We want to run VW using R data formats, but `libvw` uses VW plain text format a lot.
So I propose to create a function:

```
vw.load(model = vw_mdl, train_data, test_data, formula = y ~ .)
```

This function will load data into the VW model.
It will first convert data from R format to VW plain format and then create a cache file to avoid the use of parser again. Right now only for data frame but I will return to that later.