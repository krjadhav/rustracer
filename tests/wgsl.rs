#[test]
fn pathtrace_wgsl_parses() {
    let src = include_str!("../src/shaders/pathtrace.wgsl");
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| {
        panic!("{}", e.emit_to_string(src));
    });
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
}
