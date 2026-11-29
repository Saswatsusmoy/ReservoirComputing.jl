# Context-aware `Extend` state-modifier regression tests.
begin
    using LuxCore: AbstractLuxWrapperLayer, apply, setup
    import LuxCore: initialstates
    using Random: AbstractRNG, MersenneTwister
    using ReservoirComputing
    using Test

    const _EXTEND_MODIFIER = Extend(Collect())
    const _EXTEND_INPUT = Float32[0.25, -0.5, 0.75]
    const _EXTEND_RESERVOIR_INIT = rand_sparse(; sparsity = 1.0)

    __zero_knowledge(x) = zeros(eltype(x), 1)

    struct _FeedbackWrapper{C, F} <: AbstractLuxWrapperLayer{:cell}
        cell::C
        transform::F
    end

    _derive_feedback(pair) = (first(pair) + last(pair), Float32[sum(last(pair))])

    function initialstates(rng::AbstractRNG, wrapper::_FeedbackWrapper)
        return initialstates(rng, StatefulLayer(wrapper.cell))
    end

    function (wrapper::_FeedbackWrapper)(pair, ps, st)
        return apply(StatefulLayer(wrapper.cell), wrapper.transform(pair), ps, st)
    end

    function __check_extended_model(model; feature_slice = identity)
        ps, st = setup(MersenneTwister(311), model)
        features, _ = ReservoirComputing.__partial_apply(
            model, _EXTEND_INPUT, ps, st
        )
        selected_features = vec(feature_slice(features))
        @test selected_features[1:length(_EXTEND_INPUT)] == _EXTEND_INPUT
        output, _ = apply(model, _EXTEND_INPUT, ps, st)
        @test size(output, 1) == 1
        return nothing
    end

    @testset "Extend receives the model input in state_modifiers" begin
        models = (
            ESN(
                3, 5, 1; init_reservoir = _EXTEND_RESERVOIR_INIT,
                state_modifiers = (_EXTEND_MODIFIER,)
            ),
            ResESN(
                3, 5, 1; init_reservoir = _EXTEND_RESERVOIR_INIT,
                state_modifiers = (_EXTEND_MODIFIER,)
            ),
            ES2N(
                3, 5, 1; init_reservoir = _EXTEND_RESERVOIR_INIT,
                state_modifiers = (_EXTEND_MODIFIER,)
            ),
            EuSN(
                3, 5, 1; init_reservoir = _EXTEND_RESERVOIR_INIT,
                state_modifiers = (_EXTEND_MODIFIER,)
            ),
            EIESN(
                3, 5, 1; init_reservoir = _EXTEND_RESERVOIR_INIT,
                state_modifiers = (_EXTEND_MODIFIER,)
            ),
            AdditiveEIESN(
                3, 5, 1; init_reservoir = _EXTEND_RESERVOIR_INIT,
                state_modifiers = (_EXTEND_MODIFIER,)
            ),
            LIFESN(
                3, 5, 1; init_reservoir = _EXTEND_RESERVOIR_INIT,
                state_modifiers = (_EXTEND_MODIFIER,)
            ),
            RMNESN(
                3, 4, 5, 1; init_reservoir = _EXTEND_RESERVOIR_INIT,
                state_modifiers = (_EXTEND_MODIFIER,)
            ),
            RMNResESN(
                3, 4, 5, 1; init_reservoir = _EXTEND_RESERVOIR_INIT,
                state_modifiers = (_EXTEND_MODIFIER,)
            ),
            InputDelayESN(
                3, 5, 1; num_delays = 1,
                init_reservoir = _EXTEND_RESERVOIR_INIT,
                state_modifiers = (_EXTEND_MODIFIER,)
            ),
            StateDelayESN(
                3, 5, 1; num_delays = 1,
                init_reservoir = _EXTEND_RESERVOIR_INIT,
                state_modifiers = (_EXTEND_MODIFIER,)
            ),
            DelayESN(
                3, 5, 1; num_input_delays = 1, num_state_delays = 1,
                init_reservoir = _EXTEND_RESERVOIR_INIT,
                state_modifiers = (_EXTEND_MODIFIER,)
            ),
            DeepESN(
                3, 5, 1; depth = 1,
                init_reservoir = _EXTEND_RESERVOIR_INIT,
                state_modifiers = _EXTEND_MODIFIER
            ),
            DeepESN(
                3, 5, 1; depth = 2,
                init_reservoir = _EXTEND_RESERVOIR_INIT,
                state_modifiers = _EXTEND_MODIFIER
            ),
            NGRC(
                3, 1; num_delays = 1,
                state_modifiers = (_EXTEND_MODIFIER,)
            ),
        )

        for model in models
            __check_extended_model(model)
        end

        hybrid = HybridESN(
            __zero_knowledge, 1, 3, 5, 1;
            init_reservoir = _EXTEND_RESERVOIR_INIT,
            state_modifiers = (_EXTEND_MODIFIER,)
        )
        __check_extended_model(hybrid; feature_slice = Base.Fix2(getindex, 2:9))
    end

    @testset "readout_in_dims supports custom dimension-changing modifiers" begin
        model = ESN(
            3, 5, 1;
            init_reservoir = _EXTEND_RESERVOIR_INIT,
            state_modifiers = (Pad(),),
            readout_in_dims = 6
        )
        ps, st = setup(MersenneTwister(311), model)
        output, _ = apply(model, _EXTEND_INPUT, ps, st)
        @test size(output) == (1, 1)

        @test_throws ArgumentError ESN(3, 5, 1; readout_in_dims = 0)
    end

    @testset "collectstates preserves each external input" begin
        model = ESN(
            3, 5, 1;
            init_reservoir = _EXTEND_RESERVOIR_INIT,
            state_modifiers = (_EXTEND_MODIFIER,)
        )
        ps, st = setup(MersenneTwister(311), model)
        data = Float32[1 2 3; 4 5 6; 7 8 9]
        states, _ = collectstates(model, data, ps, st)
        @test states[1:3, :] == data
    end

    @testset "output feedback supplies the driving input to Extend" begin
        model = ESN(
            3, 5, 1; use_feedback = true, init_reservoir = _EXTEND_RESERVOIR_INIT,
            state_modifiers = (_EXTEND_MODIFIER,)
        )
        ps, st = setup(MersenneTwister(311), model)
        data = Float32[1 2 3; 4 5 6; 7 8 9]
        teacher = Float32[4 5 6]
        states, _ = collectstates(model, (data, teacher), ps, st)
        @test states[1:3, :] == data

        outputs = map(((model.reservoir,), (identity, model.reservoir))) do layers
            chained = ReservoirComputer(
                ReservoirChain(ReservoirChain(layers...)), _EXTEND_MODIFIER,
                ReservoirChain(identity),
            )
            chain_ps, chain_st = setup(MersenneTwister(311), chained)
            output, _ = chained((data[:, 1], teacher[:, 1]), chain_ps, chain_st)
            @test vec(output)[1:3] == data[:, 1]
            return output
        end
        @test first(outputs) == last(outputs)

        synthesized_inputs = (
            ReservoirChain(_derive_feedback, model.reservoir),
            _FeedbackWrapper(model.reservoir.cell, _derive_feedback),
        )
        input = (data[:, 1], data[:, 2])
        outputs = map(synthesized_inputs) do reservoir
            composed = ReservoirComputer(reservoir, _EXTEND_MODIFIER, ReservoirChain(identity))
            composed_ps, composed_st = setup(MersenneTwister(311), composed)
            output, _ = composed(input, composed_ps, composed_st)
            @test first(output) === input
            return output
        end
        @test first(outputs) == last(outputs)
    end

    @testset "teacher feedback remains explicit for custom wrappers" begin
        cell = ESNCell(
            3 => 5; use_feedback = true, feedback_dims = 1,
            init_reservoir = _EXTEND_RESERVOIR_INIT,
        )
        readout = LinearReadout(8 => 1; include_collect = false)
        direct = ReservoirComputer(StatefulLayer(cell), _EXTEND_MODIFIER, readout)
        wrapped = ReservoirComputer(_FeedbackWrapper(cell, identity), _EXTEND_MODIFIER, readout)
        ps, st = setup(MersenneTwister(311), direct)
        data = Float32[1 2 3; 4 5 6; 7 8 9]
        teacher = Float32[4 5 6]

        for (operation, input) in (
                (collectstates, (data, teacher)),
                (predict, (data, teacher)),
                (predict, data),
            )
            @testset "$operation with $(typeof(input))" begin
                expected, direct_st = operation(direct, input, ps, st)
                actual, wrapped_st = operation(wrapped, input, ps, st)
                @test actual == expected
                @test wrapped_st.reservoir.carry == direct_st.reservoir.carry
            end
        end
    end

    @testset "training and prediction consume extended features" begin
        model = ESN(
            2, 4, 2;
            init_reservoir = _EXTEND_RESERVOIR_INIT,
            state_modifiers = (_EXTEND_MODIFIER,)
        )
        ps, st = setup(MersenneTwister(311), model)
        data = reshape(Float32.(1:16), 2, 8) ./ 10
        (ps_trained, st_trained), states = train(
            model, data, data, ps, st;
            objective = RidgeRegression(Float32, 1.0f-6),
            return_states = true
        )
        @test states[1:2, :] == data
        @test size(ps_trained.readout.weight) == (2, 6)

        teacher_forced, _ = predict(model, data, ps_trained, st_trained)
        autoregressive, _ = predict(
            model, 3, ps_trained, st_trained; initialdata = data[:, 1]
        )
        @test size(teacher_forced) == (2, 8)
        @test size(autoregressive) == (2, 3)
        @test all(isfinite, teacher_forced)
        @test all(isfinite, autoregressive)
    end
end
