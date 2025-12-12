/*
 * Python C Extension Bindings
 * 
 * Exposes C functions to Python
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <numpy/arrayobject.h>
#include "gpu_numpy.h"

/* Module-level GPU context */
static gpu_context_t *g_default_context = NULL;

/* Function: gpu_is_available */
static PyObject* py_gpu_is_available(PyObject* self, PyObject* args) {
    gpu_device_type_t device_type = detect_gpu_device();
    int available = (device_type != GPU_DEVICE_CPU) && gpu_is_available(device_type);
    return PyBool_FromLong(available);
}

/* Function: init_context */
static PyObject* py_init_context(PyObject* self, PyObject* args) {
    int device_id = 0;
    if (!PyArg_ParseTuple(args, "|i", &device_id)) {
        return NULL;
    }
    
    gpu_device_type_t device_type = detect_gpu_device();
    g_default_context = gpu_init_context(device_type, device_id);
    
    if (g_default_context == NULL || !g_default_context->available) {
        Py_RETURN_NONE;
    }
    
    // Initialize OpenCL if needed (works for both OPENCL and ROCM devices)
    fprintf(stderr, "py_init_context: device_type=%d (OPENCL=%d, ROCM=%d)\n", device_type, GPU_DEVICE_OPENCL, GPU_DEVICE_ROCM);
    if (device_type == GPU_DEVICE_OPENCL || device_type == GPU_DEVICE_ROCM) {
        fprintf(stderr, "py_init_context: Calling opencl_init_context...\n");
        int result = opencl_init_context(g_default_context);
        fprintf(stderr, "py_init_context: opencl_init_context returned %d\n", result);
        if (result != 0) {
            fprintf(stderr, "py_init_context: opencl_init_context failed, cleaning up\n");
            gpu_free_context(g_default_context);
            g_default_context = NULL;
            Py_RETURN_NONE;
        }
        fprintf(stderr, "py_init_context: OpenCL context initialized successfully\n");
    } else {
        fprintf(stderr, "py_init_context: Device type %d, skipping OpenCL init\n", device_type);
    }
    
    Py_RETURN_NONE;
}

/* Function: should_use_gpu */
static PyObject* py_should_use_gpu(PyObject* self, PyObject* args) {
    PyArrayObject *arr;
    size_t threshold = GPU_MATMUL_THRESHOLD;
    
    if (!PyArg_ParseTuple(args, "O!|K", &PyArray_Type, &arr, &threshold)) {
        return NULL;
    }
    
    int result = should_use_gpu(arr, threshold);
    return PyBool_FromLong(result);
}

/* Function: get_default_context */
static PyObject* py_get_default_context(PyObject* self, PyObject* args) {
    if (g_default_context == NULL) {
        // Try to initialize
        PyObject *init_result = py_init_context(self, PyTuple_New(0));
        if (g_default_context == NULL) {
            Py_RETURN_NONE;
        }
    }
    
    // Return a simple indicator (in real implementation, return context object)
    if (g_default_context && g_default_context->available) {
        return PyLong_FromLong(1);
    }
    
    Py_RETURN_NONE;
}

/* Function: gpu_add - Python binding for GPU addition */
static PyObject* py_gpu_add(PyObject* self, PyObject* args) {
    PyObject *a_obj, *b_obj, *out_obj;
    PyArrayObject *a, *b, *out;
    
    fprintf(stderr, "py_gpu_add: Starting\n");
    
    if (!PyArg_ParseTuple(args, "OOO", &a_obj, &b_obj, &out_obj)) {
        fprintf(stderr, "py_gpu_add: Failed to parse arguments\n");
        return NULL;
    }
    
    fprintf(stderr, "py_gpu_add: Arguments parsed\n");
    
    // Check if objects are already arrays
    if (!PyArray_Check(a_obj)) {
        fprintf(stderr, "py_gpu_add: a_obj is not an array\n");
        PyErr_SetString(PyExc_TypeError, "First argument must be a NumPy array");
        return NULL;
    }
    if (!PyArray_Check(b_obj)) {
        fprintf(stderr, "py_gpu_add: b_obj is not an array\n");
        PyErr_SetString(PyExc_TypeError, "Second argument must be a NumPy array");
        return NULL;
    }
    if (!PyArray_Check(out_obj)) {
        fprintf(stderr, "py_gpu_add: out_obj is not an array\n");
        PyErr_SetString(PyExc_TypeError, "Third argument must be a NumPy array");
        return NULL;
    }
    
    fprintf(stderr, "py_gpu_add: All objects are arrays\n");
    
    // Cast directly - they're already PyArrayObjects
    a = (PyArrayObject*)a_obj;
    b = (PyArrayObject*)b_obj;
    out = (PyArrayObject*)out_obj;
    
    // Increment refcount since we're using them
    Py_INCREF(a);
    Py_INCREF(b);
    Py_INCREF(out);
    
    fprintf(stderr, "py_gpu_add: Arrays cast and refcount incremented\n");
    
    if (g_default_context == NULL) {
        fprintf(stderr, "py_gpu_add: Initializing context\n");
        py_init_context(self, PyTuple_New(0));
        if (g_default_context == NULL || !g_default_context->available) {
            Py_DECREF(a);
            Py_DECREF(b);
            Py_DECREF(out);
            PyErr_SetString(PyExc_RuntimeError, "GPU context not available");
            return NULL;
        }
    }
    
    fprintf(stderr, "py_gpu_add: Calling gpu_add C function\n");
    int result = gpu_add(a, b, out, g_default_context);
    
    Py_DECREF(a);
    Py_DECREF(b);
    Py_DECREF(out);
    
    fprintf(stderr, "py_gpu_add: gpu_add returned %d\n", result);
    
    if (result != 0) {
        PyErr_SetString(PyExc_RuntimeError, "GPU addition failed");
        return NULL;
    }
    
    Py_RETURN_NONE;
}

/* Function: gpu_exp - Python binding for GPU exponential */
static PyObject* py_gpu_exp(PyObject* self, PyObject* args) {
    PyArrayObject *in, *out;
    
    if (!PyArg_ParseTuple(args, "O!O!", &PyArray_Type, &in, &PyArray_Type, &out)) {
        return NULL;
    }
    
    if (g_default_context == NULL) {
        py_init_context(self, PyTuple_New(0));
        if (g_default_context == NULL || !g_default_context->available) {
            PyErr_SetString(PyExc_RuntimeError, "GPU context not available");
            return NULL;
        }
    }
    
    int result = gpu_exp(in, out, g_default_context);
    if (result != 0) {
        PyErr_SetString(PyExc_RuntimeError, "GPU exponential failed");
        return NULL;
    }
    
    Py_RETURN_NONE;
}

/* Method definitions */
static PyMethodDef module_methods[] = {
    {
        "gpu_is_available",
        py_gpu_is_available,
        METH_NOARGS,
        "Check if GPU is available"
    },
    {
        "init_context",
        py_init_context,
        METH_VARARGS,
        "Initialize GPU context"
    },
    {
        "should_use_gpu",
        py_should_use_gpu,
        METH_VARARGS,
        "Check if array should use GPU"
    },
    {
        "get_default_context",
        py_get_default_context,
        METH_NOARGS,
        "Get default GPU context"
    },
    {
        "gpu_add",
        py_gpu_add,
        METH_VARARGS,
        "GPU element-wise addition"
    },
    {
        "gpu_exp",
        py_gpu_exp,
        METH_VARARGS,
        "GPU element-wise exponential"
    },
    {NULL, NULL, 0, NULL}  /* Sentinel */
};

/* Module definition */
static struct PyModuleDef module_definition = {
    PyModuleDef_HEAD_INIT,
    "_gpu_core",
    "NumPy GPU Core Module",
    -1,
    module_methods
};

/* Module initialization */
PyMODINIT_FUNC PyInit__gpu_core(void) {
    PyObject *module;
    
    /* Import NumPy */
    import_array();
    if (PyErr_Occurred()) {
        return NULL;
    }
    
    /* Create module */
    module = PyModule_Create(&module_definition);
    if (module == NULL) {
        return NULL;
    }
    
    /* Add constants */
    PyModule_AddIntConstant(module, "GPU_MATMUL_THRESHOLD", GPU_MATMUL_THRESHOLD);
    PyModule_AddIntConstant(module, "GPU_ELEMENTWISE_THRESHOLD", GPU_ELEMENTWISE_THRESHOLD);
    PyModule_AddIntConstant(module, "GPU_REDUCTION_THRESHOLD", GPU_REDUCTION_THRESHOLD);
    
    return module;
}

