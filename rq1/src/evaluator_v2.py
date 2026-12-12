"""Bounded AST interpreter for the provisional Talkie benchmark. Never executes Python source.
Run from project root: python src/evaluator_v2.py --validate data/benchmark_v1
"""
import argparse
import ast
import json
import operator
from collections import Counter
from pathlib import Path

MAX_VALUE = 10**12
MAX_ITEMS = 256
MAX_STEPS = 20000
BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
CMPOPS = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
          ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}

class Unsupported(Exception): pass
class Limit(Exception): pass
class Returned(Exception):
    def __init__(self, value): self.value = value

# Validate all branches before interpretation, including branches never reached by tests.
ALLOWED = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return,
           ast.Assign, ast.AugAssign, ast.If, ast.For, ast.Expr, ast.Pass,
           ast.Constant, ast.Name, ast.Load, ast.Store, ast.BinOp, ast.UnaryOp,
           ast.Compare, ast.BoolOp, ast.IfExp, ast.List, ast.Tuple, ast.Call,
           ast.Attribute, ast.ListComp, ast.GeneratorExp, ast.comprehension,
           ast.Subscript, ast.Slice, ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd,
           *BINOPS, *CMPOPS)
BUILTINS = {'range','sum','len','abs','min','max','sorted','list','bool','int','all','any'}

def validate_tree(tree):
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise Unsupported('expected one solve function')
    f = tree.body[0]
    a = f.args
    if (f.name != 'solve' or len(a.args) != 1 or a.args[0].arg != 'x'
        or a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg or a.defaults
        or f.decorator_list or f.returns or a.args[0].annotation or getattr(f,'type_params',[])):
        raise Unsupported('expected def solve(x) without annotations')
    nodes = list(ast.walk(tree))
    if len(nodes) > 350: raise Limit('AST too large')
    for n in nodes:
        if not isinstance(n, ALLOWED): raise Unsupported(type(n).__name__)
        if isinstance(n, ast.FunctionDef) and n is not f: raise Unsupported('nested function')
        if isinstance(n, ast.Name) and (n.id.startswith('_') or len(n.id)>64): raise Unsupported('name')
        if isinstance(n, ast.Constant) and type(n.value) not in (int,bool,type(None)):
            raise Unsupported('constant type')
        if isinstance(n, ast.Call):
            if n.keywords: raise Unsupported('keyword arguments')
            if isinstance(n.func, ast.Name):
                if n.func.id not in BUILTINS: raise Unsupported('call '+n.func.id)
            elif not (isinstance(n.func, ast.Attribute) and n.func.attr == 'append' and isinstance(n.func.value, ast.Name)):
                raise Unsupported('call target')
        if isinstance(n, ast.Attribute) and n.attr != 'append': raise Unsupported('attribute')
        if isinstance(n, ast.Assign) and (len(n.targets)!=1 or not isinstance(n.targets[0],ast.Name)):
            raise Unsupported('assignment target')
        if isinstance(n,(ast.AugAssign,ast.For,ast.comprehension)) and not isinstance(n.target,ast.Name):
            raise Unsupported('assignment target')
        if isinstance(n,ast.For) and n.orelse: raise Unsupported('for else')
        if isinstance(n,ast.comprehension) and n.is_async: raise Unsupported('async')
        if isinstance(n, (ast.ListComp,ast.GeneratorExp)) and len(n.generators)!=1: raise Unsupported('nested comprehension')
    return f

def bounded(v):
    if type(v) is int:
        if abs(v)>MAX_VALUE: raise Limit('integer bound')
    elif type(v) in (list,tuple,range):
        if len(v)>MAX_ITEMS: raise Limit('sequence bound')
        if not isinstance(v,range):
            if any(type(x) not in (int,bool) for x in v): raise Unsupported('nested or nonnumeric sequence')
            for x in v: bounded(x)
    elif type(v) not in (bool,type(None)): raise Unsupported('value type')
    return v

class Interpreter:
    def __init__(self,x):
        self.env={'x':bounded(x.copy() if type(x) is list else x)}
        self.steps=0
    def tick(self):
        self.steps+=1
        if self.steps>MAX_STEPS: raise Limit('step budget')
    def expr(self,n):
        self.tick()
        if isinstance(n,ast.Constant): return bounded(n.value)
        if isinstance(n,ast.Name):
            if n.id not in self.env: raise ValueError('undefined variable')
            return self.env[n.id]
        if isinstance(n,ast.BinOp):
            a,b=self.expr(n.left),self.expr(n.right)
            # Prevent allocation before applying sequence multiplication/addition.
            if type(a) in (list,tuple) or type(b) in (list,tuple):
                if isinstance(n.op,ast.Mult):
                    seq,k=(a,b) if type(a) in (list,tuple) else (b,a)
                    if type(k) not in (int,bool): raise Unsupported('sequence multiplier')
                    if len(seq)*max(0,k)>MAX_ITEMS: raise Limit('sequence bound')
                elif not isinstance(n.op,ast.Add): raise Unsupported('sequence operator')
            return bounded(BINOPS[type(n.op)](a,b))
        if isinstance(n,ast.UnaryOp):
            v=self.expr(n.operand)
            if isinstance(n.op,ast.Not): return not v
            return bounded(-v if isinstance(n.op,ast.USub) else +v)
        if isinstance(n,ast.Compare):
            left=self.expr(n.left)
            for op,right in zip(n.ops,n.comparators):
                v=self.expr(right)
                if not CMPOPS[type(op)](left,v): return False
                left=v
            return True
        if isinstance(n,ast.BoolOp):
            v=None
            for child in n.values:
                v=self.expr(child)
                if isinstance(n.op,ast.And) and not v: break
                if isinstance(n.op,ast.Or) and v: break
            return v
        if isinstance(n,ast.IfExp): return self.expr(n.body if self.expr(n.test) else n.orelse)
        if isinstance(n,(ast.List,ast.Tuple)):
            values=[self.expr(i) for i in n.elts]
            return bounded(values if isinstance(n,ast.List) else tuple(values))
        if isinstance(n,ast.Subscript):
            seq=self.expr(n.value)
            if isinstance(n.slice,ast.Slice):
                idx=slice(*(self.expr(v) if v is not None else None for v in (n.slice.lower,n.slice.upper,n.slice.step)))
            else: idx=self.expr(n.slice)
            return bounded(seq[idx])
        if isinstance(n,(ast.ListComp,ast.GeneratorExp)):
            # Only list comprehensions and materialized, bounded generator expressions.
            g=n.generators[0]; seq=self.expr(g.iter); out=[]
            old=self.env.copy()
            try:
                for v in seq:
                    self.tick(); self.env[g.target.id]=v
                    if all(self.expr(c) for c in g.ifs): out.append(self.expr(n.elt))
                    if len(out)>MAX_ITEMS: raise Limit('comprehension bound')
            finally: self.env=old
            return bounded(out)
        if isinstance(n,ast.Call):
            args=[self.expr(a) for a in n.args]
            if isinstance(n.func,ast.Attribute):
                seq=self.expr(n.func.value)
                if type(seq) is not list or len(args)!=1 or type(args[0]) not in (int,bool): raise Unsupported('append arguments')
                if len(seq)>=MAX_ITEMS: raise Limit('append bound')
                seq.append(bounded(args[0])); return None
            name=n.func.id
            if name in self.env: raise Unsupported('shadowed builtin')
            funcs={'range':range,'sum':sum,'len':len,'abs':abs,'min':min,'max':max,'sorted':sorted,'list':list,'bool':bool,'int':int,'all':all,'any':any}
            return bounded(funcs[name](*args))
        raise Unsupported(type(n).__name__)
    def body(self,body):
        for n in body:
            self.tick()
            if isinstance(n,ast.Return): raise Returned(self.expr(n.value) if n.value else None)
            if isinstance(n,ast.Assign): self.env[n.targets[0].id]=self.expr(n.value)
            elif isinstance(n,ast.AugAssign):
                # Reuse the bounded binary operation path; scalar accumulators are supported.
                self.env[n.target.id]=self.expr(ast.BinOp(left=ast.Name(id=n.target.id,ctx=ast.Load()),op=n.op,right=n.value))
            elif isinstance(n,ast.If): self.body(n.body if self.expr(n.test) else n.orelse)
            elif isinstance(n,ast.For):
                seq=self.expr(n.iter)
                for v in seq:
                    self.tick(); self.env[n.target.id]=v; self.body(n.body)
            elif isinstance(n,ast.Expr): self.expr(n.value)
            elif isinstance(n,ast.Pass): pass
            else: raise Unsupported(type(n).__name__)
    def run(self,f):
        try: self.body(f.body)
        except Returned as r: return r.value
        return None

def equal(a,b):
    # bool and int are different output types, even though Python considers True == 1.
    return type(a) is type(b) and (len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b)) if type(a) is list else a==b)

def evaluate_program(program,tests):
    result={'syntax_valid':False,'supported':False,'execution_correct':False,'tests_passed':0,'total_tests':len(tests),'error':None}
    if not isinstance(program,str) or len(program)>4096:
        result['error']='program_too_large_or_invalid'; return result
    try:
        tree=ast.parse(program)
        compile(tree,'<candidate>','exec') # compilation only; never execute bytecode
        result['syntax_valid']=True
    except (SyntaxError,ValueError,RecursionError,TypeError):
        result['error']='syntax_error'; return result
    try:
        f=validate_tree(tree); result['supported']=True
        if not tests: raise ValueError('empty tests')
        for test in tests:
            if equal(Interpreter(test['input']).run(f),test['expected']): result['tests_passed']+=1
        result['execution_correct']=result['tests_passed']==len(tests)
        if not result['execution_correct']: result['error']='wrong_output'
    except Unsupported as e:
        result['supported']=False; result['error']='unsupported: '+str(e)
    except Limit as e: result['error']='resource_limit: '+str(e)
    except (ArithmeticError,TypeError,ValueError,IndexError,KeyError,RecursionError) as e: result['error']='runtime_error: '+str(e)
    return result

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--validate',type=Path,required=True); args=parser.parse_args()
    all_rows=[]
    for filename in ('train_500.jsonl','validation.jsonl','test_familiar.jsonl'):
        rows=[json.loads(line) for line in (args.validate/filename).read_text().splitlines() if line.strip()]
        results=[evaluate_program(r['program'],r['tests']) for r in rows]
        passed=sum(r['execution_correct'] for r in results)
        print(f'{filename}: {passed}/{len(rows)} programs, {sum(r["tests_passed"] for r in results)}/{sum(r["total_tests"] for r in results)} tests')
        for row,res in zip(rows,results):
            if not res['execution_correct']: print(row['id'],res)
        assert passed==len(rows), 'reference program failed'
        all_rows.extend(rows)
    assert len({r['id'] for r in all_rows})==len(all_rows)
    print('Unique reference programs:',len(all_rows))
    print('Families:',dict(sorted(Counter(r['family'] for r in all_rows).items())))
    # Negative and equivalent-code checks.
    tests=[{'input':[1,2,3], 'expected':[4,5]}, {'input':[], 'expected':[]}]
    assert evaluate_program('def solve(x):\n    return [v+2 for v in x if v>=2]',tests)['execution_correct']
    assert not evaluate_program('def solve(x):\n    return __import__("os")',tests)['supported']
    assert not evaluate_program('def solve(x):\n    if False:\n        import os\n    return []',tests)['supported']
    assert not evaluate_program('def solve(x):\n    return [1]*1000000000',tests)['execution_correct']
    assert not evaluate_program('def solve(x):\n    return 1',[{'input':0,'expected':True}])['execution_correct']
    print('Equivalent-code, type, disallowed-code and resource-limit checks passed.')

if __name__=='__main__': main()
