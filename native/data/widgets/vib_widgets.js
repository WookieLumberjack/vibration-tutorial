/**
 * The oscillator at damping ratio ζ, scaled so ω_n = 1 and k = 1: |H| is |H|k, s is s/ω_n.
 */
export class ResponseMap {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ResponseMapFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_responsemap_free(ptr, 0);
    }
    /**
     * The circle round the upper pole that cuts s = iω at the half-power points (to first order in ζ): radius
     * √2 times the pole's distance from the axis, √2·ζ. Zero when there is no half-power band to show.
     * @returns {number}
     */
    circle_radius() {
        const ret = wasm.responsemap_circle_radius(this.__wbg_ptr);
        return ret;
    }
    /**
     * |H|k at s = σ + iω.
     * @param {number} sigma
     * @param {number} w
     * @returns {number}
     */
    gain(sigma, w) {
        const ret = wasm.responsemap_gain(this.__wbg_ptr, sigma, w);
        return ret;
    }
    /**
     * The half-power frequencies [ω₁, ω₂] (ω/ω_n), exact; empty without a peak to fall from.
     * @returns {Float64Array}
     */
    half_power() {
        const ret = wasm.responsemap_half_power(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * The map's shading: a `columns` × `rows` grid over σ from `s0` to `s1` and ω from `wmax` down to −`wmax`
     * (row by row, the top first, each cell sampled at its middle), each cell the band its log₁₀ |H|k falls in,
     * 0 to `bands` − 1, the range `LOG_LO` to `LOG_HI`.
     * @param {number} s0
     * @param {number} s1
     * @param {number} wmax
     * @param {number} columns
     * @param {number} rows
     * @param {number} bands
     * @returns {Uint8Array}
     */
    levels(s0, s1, wmax, columns, rows, bands) {
        const ret = wasm.responsemap_levels(this.__wbg_ptr, s0, s1, wmax, columns, rows, bands);
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * ζ from 0 up; an unphysical ζ (negative, not a number) is taken as zero.
     * @param {number} zeta
     */
    constructor(zeta) {
        const ret = wasm.responsemap_new(zeta);
        this.__wbg_ptr = ret;
        ResponseMapFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * The peak |H|k, 1/(2ζ√(1 − ζ²)); zero when there's none (ζ ≥ 1/√2).
     * @returns {number}
     */
    peak() {
        const ret = wasm.responsemap_peak(this.__wbg_ptr);
        return ret;
    }
    /**
     * The two poles, [σ₁, ω₁, σ₂, ω₂], the upper (or the slower, when both are real) first.
     * @returns {Float64Array}
     */
    poles() {
        const ret = wasm.responsemap_poles(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * The line under the map: the poles, the peak, and the band against 2ζ.
     * @returns {string}
     */
    readout() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.responsemap_readout(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * |H|k along s = iω at `points` frequencies from −`wmax` to `wmax`: the frequency response.
     * @param {number} wmax
     * @param {number} points
     * @returns {Float64Array}
     */
    slice(wmax, points) {
        const ret = wasm.responsemap_slice(this.__wbg_ptr, wmax, points);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * @returns {number}
     */
    zeta() {
        const ret = wasm.responsemap_zeta(this.__wbg_ptr);
        return ret;
    }
    /**
     * ζ as the slider shows it.
     * @returns {string}
     */
    zeta_text() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.responsemap_zeta_text(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
}
if (Symbol.dispose) ResponseMap.prototype[Symbol.dispose] = ResponseMap.prototype.free;

/**
 * The crate's version, which `js/widgets.js` reads once loaded: the notes and their widgets come from one build.
 * @returns {string}
 */
export function version() {
    let deferred1_0;
    let deferred1_1;
    try {
        const ret = wasm.version();
        deferred1_0 = ret[0];
        deferred1_1 = ret[1];
        return getStringFromWasm0(ret[0], ret[1]);
    } finally {
        wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
    }
}
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg___wbindgen_throw_4c88d8bf264fd984: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            table.set(0, undefined);
            table.set(1024, undefined);
            table.set(1025, null);
            table.set(1026, true);
            table.set(1027, false);
        },
    };
    return {
        __proto__: null,
        "./vib_widgets_bg.js": import0,
    };
}

const ResponseMapFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_responsemap_free(ptr, 1));

function getArrayF64FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat64ArrayMemory0().subarray(ptr / 8, ptr / 8 + len);
}

function getArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

let cachedFloat64ArrayMemory0 = null;
function getFloat64ArrayMemory0() {
    if (cachedFloat64ArrayMemory0 === null || cachedFloat64ArrayMemory0.byteLength === 0) {
        cachedFloat64ArrayMemory0 = new Float64Array(wasm.memory.buffer);
    }
    return cachedFloat64ArrayMemory0;
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return decodeText(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(bytes) {
    numBytesDecoded += bytes.length;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
        cachedTextDecoder.decode();
        numBytesDecoded = bytes.length;
    }
    return cachedTextDecoder.decode(bytes);
}

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedFloat64ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (!module.ok) {
            throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
        }

        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

let __wbg_init_promise;
async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;
    if (__wbg_init_promise === undefined) {
        __wbg_init_promise = __wbg_init_once(module_or_path);
        __wbg_init_promise.catch(() => { __wbg_init_promise = undefined; });
    }
    return __wbg_init_promise;
}

async function __wbg_init_once(module_or_path) {

    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('vib_widgets_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };
